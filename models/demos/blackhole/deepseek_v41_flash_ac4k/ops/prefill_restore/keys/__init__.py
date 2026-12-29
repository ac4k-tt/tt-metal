# SPDX-License-Identifier: Apache-2.0
"""Gather an interval from the four index-key slabs directly into the Prefill grid."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from ...moe.prefill_mesh.mesh_routes import neighbor, origin, tree
from ...moe.prefill_mesh.mesh_scatter import pack, tensor_args, topology

DIR = Path(__file__).resolve().parent
PERIOD = 512
CAPACITY = PERIOD * 100
FAMILIES = (0, 0, 0, 0, 1, 1, 1, 3)


def masks():
    # Each nibble is a set of outgoing directions for a source TP rank.
    result = [0] * 32
    for c, family in enumerate(FAMILIES):
        links = list(tree(family))
        for rank in range(32):
            local = origin(rank, c)
            for _, axis, parent, _ in links:
                if parent == local:
                    result[rank] |= 1 << (c * 4 + axis)
    return result


class KeyRestore:
    def __init__(self, mesh, grid):
        if grid not in (1024, 5120):
            raise ValueError("Unknown Prefill grid")
        self.mesh, self.grid = mesh, grid
        self.plan = None

    def __call__(self, owners, targets, user, start, end):
        if not (start % PERIOD == end % PERIOD == 0 and 0 <= start < end <= start + CAPACITY):
            raise ValueError("Expected 1 to 100 blocks of 512 tokens")
        users = int(owners[0].shape[0])
        if not (users in (1, 2, 4) and 0 <= user < 4 * users):
            raise ValueError("Expected an allocated B8 or B16 user")
        for x, y, r in zip(owners, targets, (2, 2, 2, 1), strict=True):
            if tuple(x.shape)[:2] != (users, 1) or x.shape[2] % 32 or x.shape[2] * 8 * r < end:
                raise ValueError("Incompatible column-sharded key source")
            if tuple(y.shape)[:2] != (1, 1) or y.shape[2] * r * 4 < ((end + self.grid - 1) // self.grid) * self.grid:
                raise ValueError("Incompatible block-cyclic key view")
        io = [*owners, *targets]
        for value in io:
            if (
                value.device() != self.mesh
                or value.layout != ttnn.TILE_LAYOUT
                or value.dtype != ttnn.bfloat8_b
                or value.shape[-1] != 128
                or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            ):
                raise ValueError("Expected 128-wide interleaved BFP8_B keys")
        stride = [int(x.shape[2]) // 32 for x in owners]
        if self.plan is None:
            self.plan = self.prepare(io, users, stride)
            self.shape = users, stride
        if self.shape != (users, stride):
            raise ValueError("Key slab geometry changed within the model")
        values = [user, start // PERIOD, (end - start) // PERIOD]
        ttnn.bringup.run_prepared(self.plan, io, values * 4)

    def prepare(self, io, users, stride):
        mesh = self.mesh
        route = topology(mesh)
        ports = [ttnn.CoreCoord(i, 0) for i in range(8)]
        workers = [ttnn.CoreCoord(i % 12, 1 + i // 12) for i in range(100)]
        lines = [ttnn.CoreRange(workers[0], workers[95]), ttnn.CoreRange(workers[96], workers[-1])]
        lanes = ttnn.CoreRange(ports[0], ports[-1])
        all_cores = ttnn.CoreRangeSet([lanes, *lines])
        data = ttnn.CoreRangeSet(lines)
        endpoints = ttnn.CoreRangeSet([lanes])
        xy = [pack(mesh.worker_core_from_logical_core(c)) for c in ports + workers] + masks()
        cbs = [
            circular_buffer(all_cores, 0, 272, 64, ttnn.uint32),
            circular_buffer(all_cores, 1, 40, 4352, ttnn.uint32),
            circular_buffer(endpoints, 2, 8, 4352, ttnn.uint32),
            circular_buffer(data, 3, 4, 1088, ttnn.bfloat8_b),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(3)]
        credit = ttnn.get_global_semaphore_address(route.credit)
        flags = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh")) + [("PIPE_SEND", "1")]
        program = ttnn.MeshProgramDescriptor()
        src_args = [*xy, *(t.buffer_address() for t in io[:4]), *stride]
        dst_args = [*xy, *(t.buffer_address() for t in io[4:])]

        def kernel(label, area, rt, common, config, args=(), defines=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(DIR / f"{label}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=area,
                compile_time_args=[users, *args],
                common_runtime_args=common,
                runtime_args=rt,
                config=config,
                defines=list(defines),
            )

        for i, (src, coord) in enumerate(zip(route.nodes, route.coords, strict=True)):
            links, rd = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            peers = [route.nodes[neighbor(i, p // 2)] for p in range(8)]
            for w, c in enumerate(workers):
                rd[c.x][c.y] = [i, w, 0, 0, 0]
            for j, (c, dst) in enumerate(zip(ports, peers, strict=True)):
                links[c.x][c.y] = [i, j, 0, 0, 0, credit, int(dst.chip_id), int(dst.mesh_id)]
            kernels = [
                kernel("broadcast", endpoints, links, xy, ttnn.WriterConfigDescriptor(), defines=flags),
                kernel("relay", endpoints, links, xy, ttnn.ReaderConfigDescriptor()),
                kernel("source", data, rd, src_args, ttnn.ReaderConfigDescriptor(), tensor_args(io[:1])),
                kernel(
                    "assemble", data, rd, dst_args, ttnn.WriterConfigDescriptor(), [self.grid, *tensor_args(io[4:5])]
                ),
            ]
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
            for j, (c, dst) in enumerate(zip(ports, peers, strict=True)):
                args = ttnn.fabric_connection_rt_args(mesh, src, [dst], [j % 2], desc, 0, c)
                desc.kernels[0].runtime_args[c.x][c.y].extend(args)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        scalars = [(k, a) for k in range(4) for a in (2, 3, 4)]
        plan = ttnn.bringup.prepare_program(program, io, scalars)
        if plan.patch_count != 32 * (len(io) + 6 * (len(ports) + len(workers))):
            raise RuntimeError("Unexpected index-key restore argument layout")
        return plan
