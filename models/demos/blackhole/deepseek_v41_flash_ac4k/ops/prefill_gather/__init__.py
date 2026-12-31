# SPDX-License-Identifier: Apache-2.0
"""Gather model-owned BFP8 projection shards directly into a shared Prefill buffer."""

from pathlib import Path

import ttnn

from .. import tp8
from ..buffers import circular_buffer

HERE = Path(__file__).resolve().parent
PACKET = 9 * 1088


class ProjectionGather:
    """Broadcast tiled shards along the three dual-link TP8 directions in one device program."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.routes = tp8._topology(mesh)
        if ttnn.get_tt_fabric_max_payload_size_bytes() < PACKET:
            raise ValueError("Projection gather requires room for nine BFP8_B tiles")
        self.plans = {}

    def __call__(self, weight, dim, destination):
        shape = list(weight.shape)
        if len(shape) != 4 or shape[:2] != [1, 1] or dim not in (1, 2, 3):
            raise ValueError("Expected a TP8 projection shard [1, 1, K, N]")
        h, w = shape[-2:]
        shape[dim] *= 8
        if list(destination.shape) != shape or h % 32 or w % 32:
            raise ValueError("Incompatible projection buffer or incomplete tiles")
        tensors = [weight, destination]
        for tensor in tensors:
            if (
                tensor.device() != self.mesh
                or tensor.dtype != ttnn.bfloat8_b
                or tensor.layout != ttnn.TILE_LAYOUT
                or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or tuple(tensor.get_tile().tile_shape) != (32, 32)
            ):
                raise ValueError("Expected interleaved BFP8_B tiles on this mesh")
        total = h * w // 1024
        if total > 5120:
            raise ValueError("Unexpected projection shard larger than 5120 tiles")
        # Each of the two links handles one parity. Only the final pair
        # can be partial. No padding is copied into the destination.
        pages = 2 * ((total + 17) // 18)
        run = w // 32 if dim == 3 else total
        key = total, run
        if key not in self.plans:
            program = self._program(weight, destination, pages, run, total)
            plan = ttnn.bringup.prepare_program(program, tensors)
            if plan.patch_count != 2 * len(self.routes[0]):
                ttnn.generic_op(tensors, program)
                return destination
            self.plans[key] = plan
        ttnn.bringup.run_prepared(self.plans[key], tensors)
        return destination

    def _program(self, x, y, pages, run, total):
        mesh = self.mesh
        coords, nodes, credit = self.routes
        sem = ttnn.get_global_semaphore_address(credit)
        n = 108
        slots = (pages + n - 1) // n
        cores = [ttnn.CoreCoord(i, 0) for i in range(6)] + [ttnn.CoreCoord(i % 12, i // 12 + 1) for i in range(n)]
        ports = ttnn.CoreRange(cores[0], cores[5])
        workers = ttnn.CoreRange(cores[6], cores[-1])
        grid = ttnn.CoreRangeSet([ports, workers])
        senders, data = ttnn.CoreRangeSet([ports]), ttnn.CoreRangeSet([workers])
        # Give each of the two parallel fabric links its own sender
        # NoC, with a prefetcher on the opposite NoC on the same core.
        lanes = [ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores[rail:6:2]]) for rail in (0, 1)]
        writers = [
            ttnn.WriterConfigDescriptor(),
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        ]
        readers = [
            ttnn.ReaderConfigDescriptor(),
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        ]
        physical = [mesh.worker_core_from_logical_core(c) for c in cores]
        xy = [p.x + 256 * p.y for p in physical]
        io = [pages, run, total]
        fabric = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh")) + [("PIPE_SEND", "1")]
        cbs = [
            circular_buffer(grid, 0, 256, 128, ttnn.uint32),
            circular_buffer(grid, 1, 8 * slots, PACKET, ttnn.uint32),
            circular_buffer(senders, 2, 8, PACKET, ttnn.uint32),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]
        program = ttnn.MeshProgramDescriptor()

        def kernel(name, area, rt, common, config, args=(), defines=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(HERE / f"{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=area,
                compile_time_args=io + list(args),
                common_runtime_args=common,
                runtime_args=rt,
                config=config,
                defines=list(defines),
            )

        for flat, (coord, node) in enumerate(zip(coords, nodes)):
            rank = flat % 8
            out = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
            read = ttnn.RuntimeArgs()
            peers = [nodes[flat ^ tp8.AXES[i // 2]] for i in range(6)]
            for i, (core, dst) in enumerate(zip(cores[:6], peers, strict=True)):
                out[i % 2][core.x][core.y] = [rank, i, sem, int(dst.chip_id), int(dst.mesh_id)]
            for i, core in enumerate(cores[6:]):
                read[core.x][core.y] = [rank, i]
            kernels = [
                *(kernel("send", lanes[t], out[t], xy, writers[t], defines=fabric) for t in (0, 1)),
                *(kernel("prefetch", lanes[t], out[t], xy, readers[t]) for t in (0, 1)),
                kernel(
                    "read",
                    data,
                    read,
                    [*xy, x.buffer_address()],
                    ttnn.ReaderConfigDescriptor(),
                    ttnn.TensorAccessorArgs(x).get_compile_time_args(),
                ),
                kernel(
                    "write",
                    data,
                    read,
                    [y.buffer_address()],
                    ttnn.WriterConfigDescriptor(),
                    ttnn.TensorAccessorArgs(y).get_compile_time_args(),
                ),
            ]
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
            for i, (core, dst) in enumerate(zip(cores[:6], peers, strict=True)):
                routing = ttnn.fabric_connection_rt_args(mesh, node, [dst], [i % 2], desc, i % 2, core)
                desc.kernels[i % 2].runtime_args[core.x][core.y].extend(routing)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        return program
