# SPDX-License-Identifier: Apache-2.0
"""Restore a contiguous APC interval directly from the owning TP8 group's paged FP8 pool."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from ...moe.prefill_mesh.mesh_routes import neighbor
from ...moe.prefill_mesh.mesh_scatter import pack, tensor_args, topology

DIR = Path(__file__).resolve().parent
PAGES_PER_STEP, SLOTS = 5, 16


class KVRestore:
    def __init__(self, mesh):
        self.mesh = mesh
        self.plan = None
        self.shape = None

    def __call__(self, pool, table, targets, user, start, end):
        users, max_pages = map(int, table.shape)
        if users not in (1, 2, 4) or not 0 <= user < 4 * users or table.dtype != ttnn.int32:
            raise ValueError(f"Expected the B8 or B16 device page table, got {table.shape}, {table.dtype}, {user=}")
        if start % 128 or end % 128 or not 0 <= start < end <= 128 * max_pages:
            raise ValueError("Restore only complete 128-token pages")
        if len(targets) != 4 or pool.dtype not in (ttnn.fp8_e4m3, ttnn.uint8):
            raise ValueError("Expected the four compressed attention sources")
        for value, ratio in zip(targets, (2, 2, 2, 1), strict=True):
            if value.shape[2] * ratio < end or value.dtype != pool.dtype:
                raise ValueError("Incompatible KV view")
        tensors = [pool, table, *targets]
        for t in tensors:
            if (
                t.device() != self.mesh
                or t.layout != ttnn.ROW_MAJOR_LAYOUT
                or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            ):
                raise ValueError("Expected interleaved rows on this mesh")
            if t is not table and (tuple(t.shape)[:2] != (1, 1) or int(t.shape[-1]) != 512):
                raise ValueError("Expected a 512-byte pool row")
        if self.plan is None:
            self.plan = self.prepare(tensors, users, max_pages)
            self.shape = (users, max_pages)
        if self.shape != (users, max_pages):
            raise ValueError("Page table changed within a service instance")
        args = [int(user), int(start // 128), int((end - start) // 128)]
        ttnn.bringup.run_prepared(self.plan, tensors, args * 3)

    def prepare(self, io, users, max_pages):
        mesh = self.mesh
        route = topology(mesh)
        ports = [ttnn.CoreCoord(i, 0) for i in range(4)]
        workers = [ttnn.CoreCoord(i % 12, 1 + i // 12) for i in range(PAGES_PER_STEP * 20)]
        lines = [ttnn.CoreRange(workers[0], workers[95]), ttnn.CoreRange(workers[96], workers[-1])]
        lanes = ttnn.CoreRange(ports[0], ports[-1])
        all_cores = ttnn.CoreRangeSet([lanes, *lines])
        data = ttnn.CoreRangeSet(lines)
        endpoints = ttnn.CoreRangeSet([lanes])
        xy = [pack(mesh.worker_core_from_logical_core(c)) for c in ports + workers]
        cbs = [
            circular_buffer(all_cores, 0, 64, 64, ttnn.uint32),
            circular_buffer(all_cores, 1, SLOTS, 8192, ttnn.uint32),
            circular_buffer(endpoints, 2, 8, 8192, ttnn.uint32),
            # The 1M service has a final 128-token reservation page. Only
            # the local scratch size rounds up, never the table stride.
            circular_buffer(data, 3, (max_pages + 15) // 16, 64, ttnn.uint32),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(3)]
        credit = ttnn.get_global_semaphore_address(route.credit)
        flags = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh")) + [("PIPE_SEND", "1")]
        program = ttnn.MeshProgramDescriptor()
        io_args = [*xy, *(t.buffer_address() for t in io)]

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
            peers = [route.nodes[neighbor(i, p // 2)] for p in range(4)]
            for w, c in enumerate(workers):
                rd[c.x][c.y] = [i, w, 0, 0, 0]
            for j, (c, dst) in enumerate(zip(ports, peers, strict=True)):
                links[c.x][c.y] = [i, j, 0, 0, 0, credit, int(dst.chip_id), int(dst.mesh_id)]
            kernels = [
                kernel("column", endpoints, links, xy, ttnn.WriterConfigDescriptor(), defines=flags),
                kernel("prefetch", endpoints, links, xy, ttnn.ReaderConfigDescriptor()),
                kernel(
                    "restore", data, rd, io_args, ttnn.ReaderConfigDescriptor(), [4 * max_pages, *tensor_args(io[:3])]
                ),
            ]
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
            for j, (c, dst) in enumerate(zip(ports, peers, strict=True)):
                args = ttnn.fabric_connection_rt_args(mesh, src, [dst], [j % 2], desc, 0, c)
                desc.kernels[0].runtime_args[c.x][c.y].extend(args)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        scalars = [(k, a) for k in range(3) for a in (2, 3, 4)]
        plan = ttnn.bringup.prepare_program(program, io, scalars)
        if plan.patch_count != 32 * (len(io) + 3 * (2 * len(ports) + len(workers))):
            raise RuntimeError("Unexpected KV restore argument layout")
        return plan
