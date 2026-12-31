# SPDX-License-Identifier: Apache-2.0
"""Compute the shared output on otherwise idle cores of the routed return."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from .mesh_scatter import tensor_args

DIR = Path(__file__).resolve().parent


def plan(active, weight, *, other=None, column=None):
    n = active.shape[-2]
    assert tuple(active.shape) == (1, 1, n, 2304) and n in (32, 160)
    assert tuple(weight.shape)[-2:] == (288 if other is not None else 2304, 5120)
    for value, kind in ((active, ttnn.bfloat16), (weight, ttnn.bfloat8_b)):
        assert value.dtype == kind and value.layout == ttnn.TILE_LAYOUT
        assert value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.empty(
        [1, 1, n, 5120],
        device=active.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.float32,
    )
    if other is not None:
        return active, weight, out, other, column
    return active, weight, out


def locations(n):
    if n == 32:
        return [(x, y) for y in range(5, 9) for x in range(10)]
    if n == 160:
        return [(x, 9) for x in range(4, 12)]
    raise ValueError(n)


def descriptors(data, cbs, occupied=()):
    active, weight, out, *extra = data
    n = active.shape[-2]
    m = n // 32
    width = 4 if n == 32 else 1
    lanes = locations(n)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*lanes[0]), ttnn.CoreCoord(*lanes[-1]))])
    assert set(lanes).isdisjoint((c.x, c.y) for c in occupied)
    cbs.extend(
        [
            circular_buffer(grid, 11, m * 72, 2048, ttnn.bfloat16),
            circular_buffer(grid, 12, 4 * 8 * width, 1088, ttnn.bfloat8_b),
            circular_buffer(grid, 13, 2 * m * width, 4096, ttnn.float32),
        ]
    )
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(lanes):
        rt[x][y] = [i]

    def desc(name, cfg, args, tensors=()):
        return ttnn.KernelDescriptor(
            kernel_source=str(DIR / f"second_{name}.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            config=cfg,
            compile_time_args=[m, *tensor_args(tensors)],
            common_runtime_args=[v.buffer_address() for v in tensors],
            runtime_args=args,
            defines=[("TP8_STRIPES", "1")] if extra and name == "reader" else [],
        )

    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    return [
        desc("reader", ttnn.ReaderConfigDescriptor(), rt, (active, weight, *extra)),
        desc("writer", ttnn.WriterConfigDescriptor(), rt, (out,)),
        desc("compute", compute, ttnn.RuntimeArgs()),
    ]
