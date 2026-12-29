# SPDX-License-Identifier: Apache-2.0
"""One FFN front program per layer with graph-owned output buffers."""

import math
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _bits, _merged_set

from ...config import residual_rows, verify_rows
from ..mhc import register_constants
from .fast_post import add_fast_post
from .layout import weight_args

LOCAL = Path(__file__).resolve().with_name("kernels")
D = 5120
F32, BF16 = (ttnn.float32, ttnn.bfloat16)
TILE, ROW = (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)


class FFNFront:
    """Bind model mHC weights and the two downstream expert inputs."""

    def __init__(self, mesh, b_max, gamma, fn, base, scale, *, full_rows=False, local_hidden=False):
        self.tokens = verify_rows(b_max)
        self.full_rows = full_rows
        self.mesh, self.t = mesh, residual_rows(self.tokens)
        grid = mesh.compute_with_storage_grid_size()
        if grid.x < 12 or grid.y < 9:
            raise ValueError("insufficient workers for readout and post-processing")
        groups = self.t // 4
        self.project = [(x, y) for y in (1, 2, 7, 8) for x in range(2, 12)]
        self.readout = [(x, y) for y in range(3, 7) for x in range(4, 12)]
        self.finish = [(4 + i, 0) for i in range(groups)]

        self._weights(gamma, fn, base, scale)

        def allocate(shape, dtype=F32, layout=TILE, memory=ttnn.DRAM_MEMORY_CONFIG):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, memory)

        self.pre = self._upload(torch.zeros(self.t, 1, 1, 4))
        self.post = self._upload(torch.zeros(self.t, 1, 4, 1))
        self.comb = self._upload(torch.zeros(self.t, 1, 4, 4))
        hidden_memory = ttnn.L1_MEMORY_CONFIG if local_hidden else ttnn.DRAM_MEMORY_CONFIG
        self.h = allocate([1, 1, self.tokens, D], BF16, memory=hidden_memory)
        self.rm = allocate([self.tokens, 1, 1, D], BF16, ROW)

    def _upload(self, value):
        host = ttnn.from_torch(
            value.contiguous(), dtype=F32, layout=TILE, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )
        return ttnn.to_device(host, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _weights(self, gamma, fn, base, scale):
        if tuple(fn.shape) != (1, 1, 4 * D, 24):
            raise ValueError("expected model mHC projection [1, 1, 20480, 24]")
        self.wt, self.gamma = fn, gamma
        self.consts = self._upload(register_constants(base, scale))

    def bind(self, gamma, fn, base, scale, *, full_rows=False):
        """Share the five outputs. The next AttnFront consumes pre before the next FFNFront runs."""
        from copy import copy

        layer = copy(self)
        layer.full_rows = full_rows
        layer._weights(gamma, fn, base, scale)
        return layer

    def __call__(self, x, pre_a, ctrl):
        t = self.t
        packed = tuple(x.shape) == (1, 1, 4 * t, D)
        x_shape = (1, 1, 4 * t, D) if packed else (t, 1, 4, D)
        dense = self.full_rows
        if dense and not packed:
            raise ValueError("Draft FFNFront requires packed residual rows")
        if (
            tuple(x.shape) != x_shape
            or tuple(pre_a.shape) != (t, 1, 1, 4)
            or any(v.dtype != F32 or v.layout != TILE for v in (x, pre_a))
        ):
            raise ValueError(f"expected FP32 TILE X_A {x_shape} and pre_A {(t, 1, 1, 4)}")
        if (
            len(ctrl.shape) != 2
            or ctrl.shape[0] != self.tokens
            or ctrl.shape[1] < 32
            or ctrl.shape[1] % 8
            or (ctrl.dtype != ttnn.int32)
            or (ctrl.layout != ROW)
        ):
            raise ValueError("expected aligned INT32 row-major control header")
        if pre_a.memory_config() != ttnn.DRAM_MEMORY_CONFIG or not (
            x.memory_config() == ttnn.DRAM_MEMORY_CONFIG or (packed and x.memory_config() == ttnn.L1_MEMORY_CONFIG)
        ):
            raise ValueError("FFNFront expects interleaved residuals and DRAM pre_A")
        groups, blocks = (t // 4, math.ceil(t / 8))
        width = int(ctrl.shape[1]) * 4
        p, q, c = map(_merged_set, (self.project, self.finish, self.readout))
        u = _merged_set(self.project + self.finish)
        kernels, cbs = ([], [])
        sem0 = _merged_set(self.project + self.finish + self.readout)
        dma = c
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=r, initial_value=0) for i, r in enumerate((sem0, dma, dma))]
        sems.append(ttnn.SemaphoreDescriptor(id=6, core_ranges=c, initial_value=0))
        if not dense:
            sems.append(ttnn.SemaphoreDescriptor(id=4, core_ranges=p, initial_value=0))
        mesh = self.mesh

        def physical(xy):
            core = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*xy))
            return (int(core.x), int(core.y))

        x0, y0 = physical(self.readout[0])
        xs = [physical(xy)[0] for xy in self.readout[:8]]
        x0 = sum((v << 4 * i for i, v in enumerate(xs)))
        destinations = [v for xy in self.finish for v in physical(xy)]

        def buffers(workers, pages):
            for idx, count in pages:
                cbs.append(_cb(workers, idx, count, 4096, F32))

        def runtime(coords, stride=1, extra=(), lane=None):
            rt = ttnn.RuntimeArgs()
            for i, (cx, cy) in enumerate(coords):
                meta = []
                if lane is not None:
                    meta = weight_args(i, lane)
                rt[cx][cy] = [i * stride, *extra, *meta]
            return rt

        def add(name, cores, args, rt=None, tensors=()):
            config = (
                ttnn.ReaderConfigDescriptor()
                if name.endswith("_reader")
                else ttnn.WriterConfigDescriptor()
                if name.endswith("_writer")
                else ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
            )
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(LOCAL / f"{name}.cpp"),
                    defines=[("FFN_FULL_ROWS", "1")]
                    if dense and name in ("project_writer", "project_compute", "readout_reader")
                    else [("PACKED_X", "1")]
                    if packed and name in ("project_reader", "project_writer")
                    else [],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cores,
                    compile_time_args=args,
                    runtime_args=ttnn.RuntimeArgs() if rt is None else rt,
                    common_runtime_args=[v.buffer_address() for v in tensors],
                    config=config,
                )
            )

        pages = 5
        buffers(u, [(1, pages)])
        buffers(c if dense else _merged_set(self.project + self.readout), [(20, 5 * blocks)])
        buffers(p, [(10, 4 * blocks), (14, 4), (17, blocks)])
        buffers(p, [(18, 1), (12, 1), (13, 5)])
        sems.append(ttnn.SemaphoreDescriptor(id=5, core_ranges=p, initial_value=0))
        rects = []
        if dense:
            buffers(p, [(11, 16)])
            add("dense_reader", p, [t] + _acc(x) + _acc(self.wt), runtime(self.project), (x, self.wt))
        else:
            # The masked path stages the fourth stream in CB23 before packing CB11.
            buffers(p, [(11, 12), (23, 4), (19, groups)])
            for i in (0, 5, 20, 25):
                xl, yl = physical(self.project[i])
                rects.extend((xl, yl))
            add(
                "project_reader",
                p,
                [t, width, x0, y0] + rects + _acc(x) + _acc(self.wt) + _acc(ctrl),
                runtime(self.project, lane=0),
                (x, self.wt, ctrl),
            )
        add(
            "project_writer",
            p,
            [t] + _acc(self.wt) + ([] if dense else _acc(x)),
            runtime(self.project, extra=destinations, lane=None if dense else 1),
            (self.wt,) if dense else (self.wt, x),
        )
        buffers(p, [(15, 5)])
        add("project_compute", p, [blocks])
        add_fast_post(kernels, cbs, q, self.finish, self.consts, ctrl, self.pre, self.post, self.comb, full_rows=dense)
        buffers(c, [(18, 1)])
        buffers(c, [(0, blocks), (2, 1), (4, 5), (5, 1), (6, 1), (7, 5), (8, 1), (9, 5), (12, 1), (13, 1)])
        cbs.extend(_cb(c, idx, 5, 2048, BF16) for idx in (3, 10))
        cbs.append(_cb(c, 11, 5, 2048, BF16))
        add(
            "readout_reader",
            c,
            [0, 20, 7, 12, 5, 13, 6, t, 1, blocks, 5, 32, x0, y0, 8, 1, groups, width]
            + _acc(pre_a)
            + _acc(self.gamma)
            + _acc(ctrl)
            + (_acc(x) if dense else []),
            runtime(self.readout),
            (pre_a, self.gamma, ctrl, x) if dense else (pre_a, self.gamma, ctrl),
        )
        add(
            "readout_writer",
            c,
            [t, x0, y0, 1, self.tokens] + _acc(self.h) + _acc(self.rm) + _acc(self.gamma),
            runtime(self.readout),
            (self.h, self.rm, self.gamma),
        )
        add("readout_compute", c, [0, 20, 2, 3, 4, 5, 6, 7, 8, 9, 10, t, blocks, 5, _bits(D * 1e-20), 13, 1])
        outputs = (self.pre, self.post, self.comb, self.h, self.rm)
        tensors = [x, pre_a, ctrl, self.gamma, self.wt, self.consts, *outputs]
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        prog.custom_program_hash = _hash(
            62257 if dense else 62256,
            self.tokens,
            packed,
            t,
            width,
            x0,
            y0,
            tuple(self.project),
            tuple(rects),
            tuple(destinations),
            tuple(tuple(_acc(v)) for v in tensors),
        )
        ttnn.generic_op(tensors, prog)
        return outputs
