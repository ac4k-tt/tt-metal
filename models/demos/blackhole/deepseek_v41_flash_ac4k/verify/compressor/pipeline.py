# SPDX-License-Identifier: Apache-2.0
"""Compute and publish compressed KV and index keys in one device program."""

from pathlib import Path

import ttnn

from .operator import BF, FP, Output, _allocate
from .routing import rectangles as cover

DIR = Path(__file__).with_name("fused")
B8 = ttnn.bfloat8_b
DRAM, L1 = (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)


def _rectangle(x, y, width, height):
    return [(i, j) for j in range(y, y + height) for i in range(x, x + width)]


def _ranges(group):
    rects = cover(group)
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(w, z)) for x, y, w, z in rects])


def _compute(fp32=True, unpack=None):
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32, math_approx_mode=False
    )
    if unpack is not None:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[unpack] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    return cfg


def placement(ratio):
    proj = _rectangle(0, 4, 4, 2 * ratio) + _rectangle(8, 4, 4, 2 * ratio)
    columns = [(y - 4) * 8 + (3, 1, 0, 2, 6, 4, 5, 7)[x if x < 4 else x - 4] for x, y in proj]
    return (proj, columns, [(4, 8), (11, 9)], _rectangle(4, 4, 4, 4))


class _Program:
    def __init__(self, device, users, ratio):
        if users not in (1, 2, 4) or ratio not in (1, 2):
            raise ValueError("invalid compressor capacity, ratio")
        self.device, self.users, self.ratio = (device, users, ratio)
        self.kernels, self.cbs, self.io = ([], [], [])
        self.proj, self.columns, self.relay, self.pool = placement(ratio)
        self.norm = _rectangle(0, 0, 6, users)
        self.hub = [(6, 0)]
        self.index = _rectangle(8, 8, 4, 1)
        self.all = self.proj + self.relay
        self.all += self.norm + self.hub + self.index
        if ratio == 2:
            self.all += self.pool
        self.flags = [
            ("CP_RATIO", str(ratio)),
            ("CP_U", str(users)),
            ("CP_FULL", "1"),
            ("CP_LOCAL", "1"),
            ("CP_SERIAL", "0"),
            ("CP_BURST", "5"),
        ]
        self.cb(self.all, 0, 4, FP)

    def xy(self, core):
        loc = self.device.worker_core_from_logical_core(ttnn.CoreCoord(*core))
        return [int(loc.x), int(loc.y)]

    def cb(self, group, index, count, dtype=BF, *, half=None):
        size = {B8: 1088, BF: 2048, FP: 4096}[dtype]
        formats = [ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)]
        if index == 0:
            formats.append(ttnn.CBFormatDescriptor(buffer_index=4, data_format=BF, page_size=2048))
        if half is not None:
            formats.append(
                ttnn.CBFormatDescriptor(
                    buffer_index=half, data_format=BF, page_size=1024, tile=ttnn.TileDescriptor(16, 32)
                )
            )
        self.cbs.append(
            ttnn.CBDescriptor(total_size=count * size, core_ranges=_ranges(group), format_descriptors=formats)
        )

    def kernel(self, name, group, cfg, io=(), args=(), each=None, common=()):
        ct, rt = (list(args), ttnn.RuntimeArgs())
        for t in io:
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            if not any(t is other for other in self.io):
                self.io.append(t)
        if each is not None:
            for i, (x, y) in enumerate(group):
                rt[x][y] = each(i)
        uses = {
            "CP_ROW_PACK": ("project.cpp",),
            "CP_RATIO": (
                "local_read.cpp",
                "project_read.cpp",
                "project_write.cpp",
                "relay.cpp",
                "row_read.cpp",
                "row_write.cpp",
            ),
            "CP_FULL": ("project_read.cpp", "project_write.cpp"),
            "CP_LOCAL": ("project.cpp", "project_read.cpp", "project_write.cpp", "relay.cpp"),
            "CP_SERIAL": ("project.cpp",),
            "CP_BURST": ("project.cpp", "project_read.cpp"),
        }
        self.kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str((DIR / name).resolve()),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=_ranges(group),
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=[t.buffer_address() for t in io] + list(common),
                config=cfg,
                defines=[(k, v) for k, v in self.flags if k not in uses or name in uses[k]],
            )
        )

    def projection(self, h, ctrl, packed, result):
        r = self.ratio
        n = 8 * r
        if (
            tuple(packed.shape) != (1, 1, 5120, 512 * r)
            or packed.dtype != B8
            or packed.memory_config() != DRAM
            or (packed.layout != ttnn.TILE_LAYOUT)
        ):
            raise ValueError("expected the model interleaved BFP8_B compressor matrix")
        q = self.proj
        width = sum((y == q[0][1] for _, y in q[:n]))
        dest = self.xy(q[0]) + self.xy(q[n])
        count = 80 if self.users <= 2 else 160
        self.cb(q + self.relay, 22, count, half=21)
        self.cb(q, 23, 160, B8)
        self.cb(q, 16, 1, FP if r == 2 else BF)
        self.cb(q + self.relay, 18, 1)

        def targets(i):
            c = self.columns[i]
            peer = self.pool[c % 16] if r == 2 else self.hub[0]
            return [c, *self.xy(peer)]

        self.kernel("local_read.cpp", self.relay, ttnn.ReaderConfigDescriptor(), [h, ctrl])
        self.kernel(
            "relay.cpp",
            self.relay,
            ttnn.WriterConfigDescriptor(),
            [],
            args=[width],
            each=lambda i: dest[i * 2 : i * 2 + 2],
        )
        outputs = [result]
        norm = self.xy(self.norm[0]) if r == 1 else ()
        self.kernel("project_read.cpp", q, ttnn.ReaderConfigDescriptor(), [packed], each=targets, common=norm)
        if r == 1:
            self.flags.append(("CP_ROW_PACK", "1"))
        self.kernel("project.cpp", q, _compute())
        if r == 1:
            self.flags.pop()
        self.kernel("project_write.cpp", q, ttnn.WriterConfigDescriptor(), outputs, each=targets, common=norm)

    def run(self):
        grid = _ranges(self.all)
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(8)]
        ttnn.generic_op(self.io, ttnn.ProgramDescriptor(kernels=self.kernels, cbs=self.cbs, semaphores=sems))


def allocate_outputs(h, ratio, scratch=None):
    """Keep the three committed-prefix candidates distinct. Share single-layer scratch."""

    rows = int(h.shape[-2])
    if rows not in (6, 12, 24) or ratio not in (1, 2):
        raise ValueError("invalid compressor rows or ratio")
    cs = _allocate(h, 1024, FP, L1) if ratio == 2 else None
    if scratch is not None:
        return Output(cs, scratch.z, scratch.latent)
    return Output(cs, _allocate(h, 512, BF, L1), _allocate(h, 512, BF, L1))


def forward(h, ctrl, w, history, rope, *, outputs):
    """Publish candidates into fixed buffers. Acceptance commits the selected predecessor later."""
    users = int(ctrl.shape[0])
    shape = (users, 8)
    rows = users * 6
    ratio = int(w.compression.shape[-1]) // 512
    if (
        users not in (1, 2, 4)
        or tuple(ctrl.shape) != shape
        or ctrl.dtype != ttnn.int32
        or (ctrl.layout != ttnn.ROW_MAJOR_LAYOUT)
        or (ratio not in (1, 2))
    ):
        raise ValueError("invalid compressor control or weight")
    if (history.prev is None) != (ratio == 1):
        raise ValueError("only ratio two has a predecessor")
    rotations = [rope[name] for name in ("pairs", "prefix", "group_index", "cache")]
    for tensor, dims, dtype, mem in zip(
        rotations,
        ((rows, 64), (users, 64), (rows,), (users, 128, 64)),
        (BF, BF, ttnn.int32, BF),
        (L1, L1, L1, DRAM),
        strict=True,
    ):
        if (
            tuple(tensor.shape) != dims
            or tensor.dtype != dtype
            or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
            or tensor.memory_config() != mem
        ):
            raise ValueError("Expected VerifyL0 compressed rotary state")
    for value, shape, dtype in [
        (h, (rows, 5120), BF),
        (w.gamma, (1, 512), BF),
        (w.index, (512, 128), BF),
        (w.index_gamma, (1, 128), BF),
        *([(history.prev, (users, 1024), FP)] if ratio == 2 else []),
    ]:
        if (
            tuple(value.shape)[-2:] != shape
            or any(n != 1 for n in tuple(value.shape)[:-2])
            or value.layout != ttnn.TILE_LAYOUT
            or (value.dtype != dtype)
        ):
            raise ValueError(f"expected tiled {shape} {dtype}")
    for slab in (history.cache, history.head):
        count = int(slab.shape[-2])
        if (
            tuple(slab.shape) != (users, 1, count, 128)
            or count == 0
            or count % 32
            or (slab.dtype != B8)
            or (slab.layout != ttnn.TILE_LAYOUT)
        ):
            raise ValueError("expected tiled BFP8_B slab [U,1,32*n,128]")
    plan = _Program(h.device(), users, ratio)
    cs, z, latent = outputs.cs, outputs.z, outputs.latent
    if (cs is None) != (ratio == 1):
        raise ValueError("fixed compressor outputs do not match this source")
    plan.projection(h, ctrl, w.compression, cs if ratio == 2 else z)
    hub = plan.xy(plan.hub[0])
    rid = lambda i: [i]
    norm = plan.xy(plan.norm[0])
    if ratio == 2:
        plan.cb(plan.pool, 2, 1)
        plan.cb(plan.pool, 18, 1)
        plan.kernel(
            "pool_read.cpp", plan.pool, ttnn.ReaderConfigDescriptor(), [ctrl, history.prev], each=rid, common=hub + norm
        )
        plan.kernel("pool.cpp", plan.pool, _compute(unpack=0))
        plan.kernel("submit.cpp", plan.pool, ttnn.WriterConfigDescriptor(), args=[0], each=rid, common=hub + norm)
    rectangles = norm + plan.xy(plan.index[0])
    plan.kernel("hub.cpp", plan.hub, ttnn.ReaderConfigDescriptor(), [ctrl], common=rectangles)
    plan.cb(plan.norm + plan.index, 18, 1)
    plan.cb(plan.norm, 2, 2)
    plan.cb(plan.norm, 3, 6)
    plan.cb(plan.norm, 5, 1, B8)
    row_inputs = [w.gamma, w.index_gamma, *rotations, z, history.cache, history.head]
    plan.kernel(
        "row_read.cpp",
        plan.norm,
        ttnn.ReaderConfigDescriptor(),
        row_inputs,
        each=rid,
        common=hub + [history.cache.shape[-2], history.head.shape[-2]],
    )
    plan.kernel("row.cpp", plan.norm, _compute())
    plan.kernel(
        "row_write.cpp",
        plan.norm,
        ttnn.WriterConfigDescriptor(),
        [z, latent, ctrl],
        each=rid,
        common=hub,
    )
    plan.cb(plan.index, 1, 8 if users <= 2 else 16, half=6 if users <= 2 else None)
    plan.cb(plan.index, 2, 1)
    plan.cb(plan.index, 3, 16)
    plan.kernel("index_read.cpp", plan.index, ttnn.ReaderConfigDescriptor(), [w.index, z], each=rid, common=hub + norm)
    plan.kernel("index.cpp", plan.index, _compute())
    plan.kernel("submit.cpp", plan.index, ttnn.WriterConfigDescriptor(), args=[4], each=rid, common=hub + norm)
    plan.run()
    return outputs
