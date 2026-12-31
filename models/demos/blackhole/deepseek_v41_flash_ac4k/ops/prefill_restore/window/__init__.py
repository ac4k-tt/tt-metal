# SPDX-License-Identifier: Apache-2.0
"""Copy the final 128 BF16 rows from all layer rings into the already allocated handoff buffer."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from ...moe.prefill_mesh.mesh_routes import neighbor, tree
from ...moe.prefill_mesh.mesh_scatter import pack, topology

HERE = Path(__file__).resolve().parent
LAYERS = 40
WINDOW = 128


def masks():
    table = [0] * 32
    for group in range(4):
        for _, axis, parent, _ in tree(group):
            table[parent] |= 1 << (group * 8 + axis)
    return table


class WindowHandoff:
    def __init__(self, mesh):
        self.mesh = mesh
        self.compiled = {}

    def __call__(self, rings, output, start, end, *, local):
        if (
            len(rings) != LAYERS
            or start % 32
            or not WINDOW <= end - start <= (1024 if local else 5120)
            or any(tuple(t.shape) != (1, 1, 192, 512) for t in rings)
            or tuple(output.shape) != (1, 1, LAYERS * WINDOW, 512)
        ):
            raise ValueError("Incompatible P handoff geometry")
        io = [*rings, output]
        if any(
            t.dtype != ttnn.bfloat16
            or t.layout != ttnn.ROW_MAJOR_LAYOUT
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or t.device() != self.mesh
            for t in io
        ):
            raise ValueError("Handoff requires interleaved BF16 ring pages on a single mesh")
        if local not in self.compiled:
            self.compiled[local] = self.prepare(io, local)
        args = [end, start] * (1 if local else 2)
        ttnn.bringup.run_prepared(self.compiled[local], io, args)

    def prepare(self, io, local):
        mesh = self.mesh
        route = topology(mesh)
        ports = [ttnn.CoreCoord(x, 0) for x in range(8)]
        workers = [ttnn.CoreCoord(i % 10, 1 + i // 10) for i in range(LAYERS)]
        lanes = ttnn.CoreRange(ports[0], ports[-1])
        rows = ttnn.CoreRange(workers[0], workers[-1])
        grid = ttnn.CoreRangeSet([rows] if local else [rows, lanes])
        xy = [pack(mesh.worker_core_from_logical_core(c)) for c in ports + workers] + masks()
        cb = [circular_buffer(grid, 0, 128, 128, ttnn.uint32), circular_buffer(grid, 1, 17, 8192, ttnn.uint32)]
        sems = [] if local else [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]
        access = [
            *ttnn.TensorAccessorArgs(io[0]).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(io[-1]).get_compile_time_args(),
        ]
        credit = ttnn.get_global_semaphore_address(route.credit)
        defs = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))
        program = ttnn.MeshProgramDescriptor()
        for rank, coord in enumerate(route.coords):
            rt, links = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for layer, c in enumerate(workers):
                rt[c.x][c.y] = [io[layer].buffer_address(), io[-1].buffer_address(), layer, rank, 0, 0]
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "window.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=ttnn.CoreRangeSet([rows]),
                    common_runtime_args=[] if local else xy,
                    runtime_args=rt,
                    compile_time_args=access,
                    config=ttnn.ReaderConfigDescriptor(),
                    defines=[("LOCAL_WINDOW", "1")] if local else [],
                )
            ]
            if not local:
                peers = [route.nodes[neighbor(rank, i // 2)] for i in range(8)]
                for i, (c, dst) in enumerate(zip(ports, peers, strict=True)):
                    links[c.x][c.y] = [i, rank, credit, int(dst.chip_id), 0, 0, int(dst.mesh_id)]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(HERE / "broadcast.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=ttnn.CoreRangeSet([lanes]),
                        common_runtime_args=xy,
                        runtime_args=links,
                        config=ttnn.WriterConfigDescriptor(),
                        defines=defs,
                    )
                )
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cb, semaphores=sems)
            if local:
                program[ttnn.MeshCoordinateRange(coord, route.coords[-1])] = desc
                break
            for i, (c, dst) in enumerate(zip(ports, peers, strict=True)):
                args = ttnn.fabric_connection_rt_args(mesh, route.nodes[rank], [dst], [i % 2], desc, 1, c)
                desc.kernels[1].runtime_args[c.x][c.y].extend(args)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        slots = [(0, 4), (0, 5)] if local else [(0, 4), (0, 5), (1, 4), (1, 5)]
        prepared = ttnn.bringup.prepare_program(program, io, slots)
        if prepared.patch_count != (4 * LAYERS if local else 32 * (4 * LAYERS + 16)):
            raise RuntimeError("Unexpected window handoff argument layout")
        return prepared
