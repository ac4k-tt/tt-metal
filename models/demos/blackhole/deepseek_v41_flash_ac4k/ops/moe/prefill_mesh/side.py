# SPDX-License-Identifier: Apache-2.0
"""Run shared Gate/Up on spare compute cores in the EP4 dispatch program."""

from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import pf_tune

from ...buffers import circular_buffer

DIR = Path(__file__).resolve().parent


def line(y0, y1):
    return ttnn.CoreRange(ttnn.CoreCoord(0, y0), ttnn.CoreCoord(11, y1))


def workspace(sh, h):
    assert sh.dim == 5120 and sh.inter == 2304
    ckc = pf_tune.shared_ckc(sh, h.device())
    if (
        ckc.math_fidelity != ttnn.MathFidelity.HiFi2
        or not ckc.fp32_dest_acc_en
        or ckc.math_approx_mode
        or not ckc.packer_l1_acc
    ):
        raise ValueError("Shared Prefill projections require HiFi2 and FP32 accumulation with L1 packing")
    assert sh.mid_dtype == h.dtype == ttnn.bfloat16 and sh.w01.dtype == ttnn.bfloat8_b
    split = hasattr(sh, "other_w01")
    assert tuple(sh.w01.shape)[-2:] == (5120, 576 if split else 4608)
    output = ttnn.empty(
        [1, 1, h.shape[-2], 2304],
        dtype=h.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=h.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if split:
        return h, sh.w01, output, sh.other_w01, sh.column
    return h, sh.w01, output


def descriptors(data, cbs, sems):
    h = data[0]
    mesh = h.device()
    m = h.shape[-2] // 32
    assert m in (1, 5)
    workers = ttnn.CoreRangeSet([line(4, 9)])
    feeder = ttnn.CoreRangeSet([line(1, 1)])
    shared = ttnn.CoreRangeSet([line(1, 1), line(4, 9)])
    activated = circular_buffer(shared, 4, 48, 2048, ttnn.bfloat16)
    weights = circular_buffer(workers, 5, 64, 1088, ttnn.bfloat8_b)
    cbs.extend(
        [
            activated,
            weights,
            circular_buffer(workers, 6, m, 2048, ttnn.bfloat16),
            circular_buffer(feeder, 7, 17, 2048, ttnn.bfloat16),
        ]
    )
    sems.extend(ttnn.SemaphoreDescriptor(id=i, core_ranges=shared, initial_value=0) for i in (4, 5))
    args = ttnn.RuntimeArgs()
    for col in range(12):
        points = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(col, y)) for y in (1, 4, 5, 6, 7, 8, 9)]
        src = points[0]
        assert all(core.x == src.x for core in points)
        assert points[-1].y - points[1].y == 5
        args[col][1] = [src.x, src.y, 6, points[1].y, points[-1].y]
        for row in range(6):
            args[col][row + 4] = [src.x, src.y, row, row * 12 + col]
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    return [
        ttnn.KernelDescriptor(
            kernel_source=str(DIR / "side_reader.cpp"),
            source_type=source,
            core_ranges=shared,
            compile_time_args=[m, *(a for t in data for a in ttnn.TensorAccessorArgs(t).get_compile_time_args())],
            common_runtime_args=[t.buffer_address() for t in data],
            runtime_args=args,
            config=ttnn.ReaderConfigDescriptor(),
            defines=[("TP8_STRIPES", "1")] if len(data) == 5 else [],
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(DIR / "side_compute.cpp"),
            source_type=source,
            core_ranges=workers,
            defines=[("PACK_X", "1")] if m == 5 else [],
            compile_time_args=[m],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
                math_approx_mode=False,
            ),
        ),
    ]


def residual_unpack(n, bands):
    if n == 32:
        return bands
    return [line(2, 3), bands[-1]]
