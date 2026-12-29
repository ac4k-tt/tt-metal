# SPDX-License-Identifier: Apache-2.0
"""Stream the eight TP8 input stripes and weight shards through an FP32 output projection."""

from pathlib import Path

import ttnn
from .. import tp8
from ..buffers import circular_buffer

HERE = Path(__file__).resolve().parent
DRAM = ttnn.DRAM_MEMORY_CONFIG


def geometry(n):
    assert n in (32, 160)
    per = n // 32
    height = 1 if n == 32 else 4
    return height, per, 8 * per // height


def area(c0, r0, c1, r1):
    return ttnn.CoreRange(ttnn.CoreCoord(c0, r0), ttnn.CoreCoord(c1, r1))


class OutputProjection:
    def __init__(self, md):
        self.md = md
        self.ports = [ttnn.CoreCoord(10 + i % 2, i // 2) for i in range(6)]
        self.plans = {}
        self.coords, self.nodes, _ = tp8._topology(md)
        self.credit = ttnn.create_global_semaphore(md, ttnn.CoreRangeSet([area(10, 0, 11, 2)]), 0)

    def __call__(self, a, b):
        n = int(a.shape[2]) // 8
        if n not in (32, 160) or tuple(a.shape) != (1, 1, 8 * n, 1024) or tuple(b.shape) != (1, 1, 1024, 5120):
            raise ValueError("Expected TP8 projection operands [8n,1024] and [1024,5120]")
        for operand in (a, b):
            if (
                operand.device() != self.md
                or operand.dtype != ttnn.bfloat8_b
                or operand.layout != ttnn.TILE_LAYOUT
                or operand.memory_config() != DRAM
                or tuple(operand.get_tile().tile_shape) != (32, 32)
            ):
                raise ValueError("Output projection requires full-sized interleaved BFP8_B tiles")
        shape = (1, 1, n, 5120)
        y = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.md, DRAM)
        io = [a, b, y]
        if n not in self.plans:
            program = self.program(n, io)
            plan = ttnn.bringup.prepare_program(program, io)
            if plan.patch_count != 3 * len(self.coords):
                ttnn.generic_op(io, program)
                return y
            self.plans[n] = plan
        ttnn.bringup.run_prepared(self.plans[n], io)
        return y

    def program(self, n, io):
        m, per, rows = geometry(n)
        md = self.md
        cores = [ttnn.CoreCoord(c, r) for r in range(rows) for c in range(10)]
        worker_area = area(0, 0, 9, rows - 1)
        port_area = area(10, 0, 11, 2)
        grid = ttnn.CoreRangeSet([worker_area, port_area])
        group = ttnn.CoreRangeSet([worker_area])
        pt = md.worker_core_from_logical_core
        points = [pt(c) for c in self.ports + cores]
        xy = [p.x + 256 * p.y for p in points]
        m0 = pt(cores[0])
        m1 = pt(cores[-1])
        assert all(p.y == m0.y + i // 10 and p.x == points[6 + i % 10].x for i, p in enumerate(points[6:]))
        cb = [
            circular_buffer(grid, 0, 256, 128, ttnn.uint32),
            circular_buffer(grid, 1, m * 32, 1088, ttnn.bfloat8_b),
            *[circular_buffer(grid, i, 64, 1088, ttnn.bfloat8_b) for i in (2, 3, 4)],
            circular_buffer(grid, 5, m * 2, 2048, ttnn.bfloat16),
            *[circular_buffer(grid, i, per, 4096, ttnn.uint32) for i in (6, 7)],
            circular_buffer(group, 8, 2 * m * 32, 1088, ttnn.bfloat8_b),
            circular_buffer(group, 9, 2 * 2 * 32, 1088, ttnn.bfloat8_b),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(6)]
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False, dst_full_sync_en=True
        )

        def kernel(name, area, rt, common, config, tensors=(), defs=()):
            args = [n]
            for tensor in tensors:
                args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
            return ttnn.KernelDescriptor(
                kernel_source=str(HERE / f"{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=area,
                compile_time_args=args,
                common_runtime_args=common,
                runtime_args=rt,
                config=config,
                defines=list(defs),
            )

        def workers(rank):
            rt = ttnn.RuntimeArgs()
            for c, p in zip(cores, points[6:], strict=True):
                rt[c.x][c.y] = [c.y, c.x, rank, m0.y, m1.y, m0.x, m1.x, p.x, p.y]
            return [
                kernel(
                    "input",
                    group,
                    rt,
                    [*xy, io[0].buffer_address(), io[1].buffer_address()],
                    ttnn.ReaderConfigDescriptor(),
                    io[:2],
                ),
                kernel("output", group, rt, [*xy, io[2].buffer_address()], ttnn.WriterConfigDescriptor(), io[2:]),
                kernel("compute", group, ttnn.RuntimeArgs(), [], cfg),
            ]

        ports = ttnn.CoreRangeSet([port_area])
        cb.extend([circular_buffer(ports, 10, 8, 8704, ttnn.uint32), circular_buffer(ports, 11, 8, 4096, ttnn.uint32)])
        rails = [ttnn.CoreRangeSet([area(col, 0, col, 2)]) for col in (10, 11)]
        readers = [
            ttnn.ReaderConfigDescriptor(),
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        ]
        writers = [
            ttnn.WriterConfigDescriptor(),
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        ]

        def launch(rank, headers, flags):
            rt = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
            for j, core in enumerate(self.ports):
                rt[j % 2][core.x][core.y] = [rank, j, *headers[j]]
            kernels = [
                *(kernel("send", rails[j], rt[j], xy, writers[j], defs=flags) for j in range(2)),
                *(kernel("prefetch", rails[j], rt[j], xy, readers[j]) for j in range(2)),
                *workers(rank),
            ]
            return ttnn.ProgramDescriptor(kernels=kernels, cbs=cb, semaphores=sems)

        if ttnn.get_tt_fabric_max_payload_size_bytes() < 8704:
            raise ValueError("Output projection needs an eight-tile BFP8_B packet")
        flags = list(ttnn.get_fabric_kernel_defines(md, "Mesh")) + [("PIPE_SEND", "1")]
        program = ttnn.MeshProgramDescriptor()
        sem = ttnn.get_global_semaphore_address(self.credit)
        for flat, (coord, src) in enumerate(zip(self.coords, self.nodes, strict=True)):
            peers = [self.nodes[flat ^ tp8.AXES[v // 2]] for v in range(6)]
            params = [[sem, int(p.chip_id), int(p.mesh_id)] for p in peers]
            desc = launch(flat % 8, params, flags)
            for j, (core, dst) in enumerate(zip(self.ports, peers, strict=True)):
                routing = ttnn.fabric_connection_rt_args(md, src, [dst], [j % 2], desc, j % 2, core)
                desc.kernels[j % 2].runtime_args[core.x][core.y].extend(routing)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        return program
