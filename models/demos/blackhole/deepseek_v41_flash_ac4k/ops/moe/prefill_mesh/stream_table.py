# SPDX-License-Identifier: Apache-2.0
"""Prepare one BF8 tile per contiguous 1024-element expert row segment."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from .mesh_scatter import tensor_args, topology

DIR = Path(__file__).resolve().parent


def pack_rows(y, parts):
    _, _, counts, _, ids = parts
    chunk = int(ids.shape[-2]) * 32
    cached, y = y
    mesh = y.device()
    assert y.dtype == ttnn.bfloat8_b and y.layout == ttnn.TILE_LAYOUT
    assert counts.dtype == ids.dtype == ttnn.uint32
    assert tuple(ids.shape) == (chunk // 32, 512)
    assert tuple(counts.shape) == (1, 384)
    assert len(y.shape) == 2 and y.shape[-1] == 5120 and y.shape[0] % 32 == 0
    route = topology(mesh)
    n = route.workspace.row_cache(chunk)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    spec = ttnn.ShardSpec(grid, [n * 32, 1024], ttnn.ShardOrientation.ROW_MAJOR)
    cache = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    resident = ttnn.empty([120 * n * 32, 1024], dtype=y.dtype, layout=y.layout, device=mesh, memory_config=cache)
    overflow = max(32, y.shape[0] * 5 - 120 * n * 32)
    spill = ttnn.empty(
        [overflow, 1024], dtype=y.dtype, layout=y.layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tensors = [y, counts, cached, resident, spill]
    key = ("pack", chunk, cached.shape[0])
    if route.replay(key, tensors):
        return resident, spill, ids
    rt = ttnn.RuntimeArgs()
    for w in range(120):
        rt[w % 12][w // 12] = [w]

    def kernel(role, config, tensors=()):
        extra = []
        if role == "reader":
            extra = [cached.buffer_address(), cached.shape[0] // (120 * 32)]
        return ttnn.KernelDescriptor(
            kernel_source=str(DIR / f"stream_table_{role}.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[n, *tensor_args(tensors)],
            runtime_args=rt,
            common_runtime_args=[t.buffer_address() for t in tensors] + extra,
            config=config,
        )

    kernels = [
        kernel("reader", ttnn.ReaderConfigDescriptor(), [y, counts]),
        kernel("writer", ttnn.WriterConfigDescriptor(), [spill]),
        kernel("compute", ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False)),
    ]
    cbs = [
        circular_buffer(grid, 0, 96, 1088, y.dtype),
        circular_buffer(grid, 1, 1, 1536, ttnn.uint32),
        circular_buffer(grid, 16, 32, 2048, ttnn.bfloat16),
        ttnn.cb_descriptor_from_sharded_tensor(17, resident),
        circular_buffer(grid, 18, 64, 1088, y.dtype),
    ]
    route.launch(key, tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs), len(tensors))
    return resident, spill, ids
