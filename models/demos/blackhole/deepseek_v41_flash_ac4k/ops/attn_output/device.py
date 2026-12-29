# SPDX-License-Identifier: Apache-2.0
"""Rotate, project, reduce TP8 partials and expand the residual in one program."""

from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused, mhc_expand3
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb

from ...config import residual_rows, verify_rows
from .collective import AttnOutputTP8, _grid
from .projection.device import WoAB, _kernel

HERE = Path(__file__).resolve().parent / "kernels"
BF, FP = (ttnn.bfloat16, ttnn.float32)


def coords(cores):
    return [(p.x, p.y) for p in cores]


def assign(cores, stride=1):
    rt = ttnn.RuntimeArgs()
    for i, p in enumerate(cores):
        rt[p.x][p.y] = [stride * i]
    return rt


def math(fp32):
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32)


def addresses(*args):
    return [t.buffer_address() for t in args]


class AttnOutput:
    def __init__(self, mesh, wo_a, wo_b, b_max):
        self.mesh = mesh
        self.page = 16384
        self.tokens = verify_rows(b_max)
        self.t = t = residual_rows(self.tokens)
        self.proposal_rows = None
        self.mm = mm = WoAB(mesh, wo_a, wo_b, capacity=self.tokens)
        grid = mesh.compute_with_storage_grid_size()
        pool = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in coords(mm.cores)]
        self.rot = pool[: 2 * self.tokens]
        self.tp = AttnOutputTP8(mesh, t, coords(mm.cores + self.rot))
        excluded = set(coords(self.tp.cores))
        self.post = [p for p in pool[2 * self.tokens :] if (p.x, p.y) not in excluded][:40]
        if len(self.post) != 40:
            raise ValueError("need 40 mHC workers")
        used = mm.cores + self.rot + self.post + self.tp.cores
        self.all = _grid(used)

        def l1(shape, layout=ttnn.TILE_LAYOUT):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), BF, layout, mesh, ttnn.L1_MEMORY_CONFIG)

        pages = 81920 * mm.mt // self.page
        self.c = l1([pages, self.page // 2], ttnn.ROW_MAJOR_LAYOUT)
        self.partial = l1([1, 1, 32, 5120])
        self.y = l1([1, 1, 32, 5120])

    def rotation(self, heads, cos, neg_sin, ctrl):
        t, cores = (self.tokens, _grid(self.rot))
        # Select the inverse RoPE formula by the residual schedule. B4
        # uses B8's rounding boundaries with a six-row input stride.
        tiled = heads.layout == ttnn.TILE_LAYOUT
        if self.proposal_rows is not None:
            from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import unfused_rotation

            unf = unfused_rotation(5 * (self.t // 6))
        else:
            unf = self.t == 12
        tables = Path(attn_fused.KDIR)
        rt = assign(self.rot)
        direct = int(heads.memory_config().buffer_type == ttnn.BufferType.L1)
        comp = tables.parent / "ol_kernels/qpost2_compute.cpp" if unf else tables / "post_compute.cpp"
        rd = HERE / "rotate_reader.cpp"
        args = addresses(heads, ctrl, self.c) + [p.x | p.y << 16 for p in self.mm.phys]
        reader = addresses(heads, cos, neg_sin)
        kernels = [
            _kernel(
                rd,
                cores,
                [t, direct, int(unf)] + _acc(heads) + _acc(cos) + _acc(neg_sin),
                rt,
                reader,
                ttnn.ReaderConfigDescriptor(),
            ),
            _kernel(
                HERE / "rotate_writer.cpp",
                cores,
                [t, ctrl.shape[-1] * 4, self.page] + _acc(heads) + _acc(ctrl) + _acc(self.c),
                rt,
                args,
                ttnn.WriterConfigDescriptor(),
            ),
            _kernel(comp, cores, [0, 1, 4, int(unf), 6, 7, 8, 9], ttnn.RuntimeArgs(), [], math(not unf)),
        ]
        if tiled:
            for kernel in kernels[:2]:
                kernel.defines = [("TILED_HEADS", "1")]
                if heads.shape[2] == 25:
                    kernel.defines = [*kernel.defines, ("DRAFT_THREE_QUERIES", "1")]
        sizes = [2048, 2048, 256, 1024, 2048, 6144 if tiled else 4096, 2048, 2048, 2048, 2048]
        cbs = [_cb(cores, i, 1, size, BF) for i, size in enumerate(sizes)]
        return (kernels, cbs)

    def residual(self, ctrl, x, post, comb, out):
        t = self.t
        cores = _grid(self.post)
        rows = t // 4
        entry = tuple(x.shape) == (t, 5120)
        path = Path(mhc_expand3.KDIR)
        rt = assign(self.post, stride=4)
        # Layer zero consumes the BF16 embedding residual. Later layers use the
        # four FP32 streams produced by FFNPost or updated by Engram.
        rd_ct = [t, ctrl.shape[-1] * 4]
        wr_ct = [3, 0, 4, t, 160, 4, 0]
        reader = _kernel(
            HERE / "post_reader.cpp",
            cores,
            rd_ct + _acc(x) + _acc(self.y) + _acc(ctrl),
            rt,
            addresses(x, self.y, ctrl),
            ttnn.ReaderConfigDescriptor(),
        )
        if entry:
            reader.defines = [("AO_ENTRY", "1")]
        packed = tuple(out.shape) == (1, 1, t * 4, 5120)
        if packed:
            reader.defines = [*reader.defines, ("SPLIT_REDUCED", "1")]
        writer = _kernel(
            HERE / "packed_writer.cpp" if packed else path / "mhc_expand4_writer.cpp",
            cores,
            wr_ct + _acc(out) + _acc(comb) + _acc(post) + (_acc(self.y) + _acc(ctrl) if packed else []),
            rt,
            addresses(out, comb, post, self.y, ctrl) if packed else addresses(out, comb, post),
            ttnn.WriterConfigDescriptor(),
        )
        compute = _kernel(HERE / "post_compute.cpp", cores, [rows, int(packed)], ttnn.RuntimeArgs(), [], math(True))
        pages = (rows, 4 * rows, 2, 8, (t + 7) // 8)
        cbs = [_cb(cores, i, n, 4096, FP) for i, n in enumerate(pages)]
        if packed:
            cbs.append(_cb(cores, 5, 1, 128, ttnn.uint32))
        return [reader, writer, compute], cbs

    def bind(self, wo_a, wo_b, *, proposal_rows=None):
        """Share the workspace while binding layer-specific weights and projection arithmetic."""
        from copy import copy

        if proposal_rows is not None and proposal_rows != 5 * (self.tokens // 6):
            raise ValueError("expected five Draft queries per slot")
        layer = copy(self)
        layer.proposal_rows = proposal_rows
        layer.mm = copy(self.mm)
        layer.mm.wa, layer.mm.wb = (wo_a, wo_b)
        return layer

    def __call__(self, heads, cos, neg_sin, ctrl, x, post, comb, pre, out):
        t = self.t
        layout = (heads.layout, tuple(heads.shape))
        if (
            layout
            not in (
                (ttnn.ROW_MAJOR_LAYOUT, (1, 32, self.tokens, 512)),
                (ttnn.TILE_LAYOUT, (1, self.tokens, 9, 512)),
                (ttnn.TILE_LAYOUT, (1, self.tokens // 3, 25, 512)),
            )
            or (heads.layout == ttnn.TILE_LAYOUT) != (self.proposal_rows is not None)
            or heads.dtype != BF
            or tuple(ctrl.shape) != (1, 32)
            or (ctrl.dtype != ttnn.int32)
            or (ctrl.layout != ttnn.ROW_MAJOR_LAYOUT)
            or (x.buffer_address() == out.buffer_address())
        ):
            raise ValueError("invalid input layout or aliased residual")
        if tuple(x.shape) == (t, 5120):
            if x.dtype != BF or x.layout != ttnn.ROW_MAJOR_LAYOUT or x.memory_config() != ttnn.L1_MEMORY_CONFIG:
                raise ValueError("expected L0 BF16 row-major residual in interleaved L1")
        elif (
            tuple(x.shape) not in ((t, 1, 4, 5120), (1, 1, t, 20480))
            or x.dtype != FP
            or x.layout != ttnn.TILE_LAYOUT
            or x.is_sharded()
        ):
            raise ValueError("expected interleaved FP32 tile residual")
        for v in (cos, neg_sin):
            shape = (self.tokens, 32)
            layout = ttnn.ROW_MAJOR_LAYOUT
            if (
                tuple(v.shape) != shape
                or v.dtype != BF
                or v.layout != layout
                or v.is_sharded()
                or (v.memory_config() != ttnn.L1_MEMORY_CONFIG)
            ):
                raise ValueError("invalid rotation coefficients")
        for v, dtype, shape in (
            (comb, FP, (t, 1, 4, 4)),
            (post, FP, (t, 1, 4, 1)),
            (out, FP, (1, 1, 4 * t, 5120) if out.shape[0] == 1 else (t, 1, 4, 5120)),
            (pre, FP, (t, 1, 1, 4)),
        ):
            if tuple(v.shape) != shape or v.dtype != dtype or v.layout != ttnn.TILE_LAYOUT:
                raise ValueError((v.shape, v.dtype, v.layout, shape))
        rotation, rotation_cbs = self.rotation(heads, cos, neg_sin, ctrl)
        expand, expand_cbs = self.residual(ctrl, x, post, comb, out)
        targets = coords([self.mesh.worker_core_from_logical_core(p) for p in self.tp.reducers])
        projection, projection_cbs, operands = self.mm.descriptor(
            self.c, self.partial, targets, ctrl, hifi4=self.proposal_rows is not None
        )
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.all, initial_value=0) for i in range(4)]
        if out.shape[0] == 1:
            sems.append(ttnn.SemaphoreDescriptor(id=4, core_ranges=_grid(self.post), initial_value=0))
        program = ttnn.MeshProgramDescriptor()
        for region, reduce in self.tp.descriptors(self.partial, self.y, self.post):
            program[region] = ttnn.ProgramDescriptor(
                kernels=[*rotation, *projection, *reduce.kernels, *expand],
                cbs=[*rotation_cbs, *projection_cbs, *reduce.cbs, *expand_cbs],
                semaphores=sems,
            )
        tensors = [heads, cos, neg_sin, ctrl, x, post, comb, *operands, *self.tp.workspace, self.y, out]
        ttnn.generic_op(tensors, program)
        return out, pre
