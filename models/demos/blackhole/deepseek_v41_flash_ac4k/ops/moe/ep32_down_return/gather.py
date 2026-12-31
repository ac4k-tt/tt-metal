# SPDX-License-Identifier: Apache-2.0
"""Gather native BFP8_B activation bytes into the expert order consumed by Gate/Up."""

import ttnn

from ...buffers import circular_buffer
from ..prefill_mesh.mesh_scatter import tensor_args
from .layout import DRAM, KERNELS, UINT, _validate, tensor_signature
from .workspace import workspace


def gather_activations(packets, ends, indices):
    """Convert the 5,440-byte payloads of gathered EP32 packets to tiled BFP8_B.

    Supply the ends and indices returned by prepare_layout for the same packet
    tensor. Each rank writes only its own padded expert ranges. Rows after
    ends[0] * 32 are outside the ranges consumed by Gate/Up.
    """
    mesh = packets.device()
    tokens = int(packets.shape[-2])
    capacity = int(indices.shape[0])
    if tuple(mesh.shape) != (8, 4) or tokens % 1024 or not 1024 <= tokens <= 131072:
        raise ValueError("Expected 32 equal inputs of 32 to 4096 rows on an 8 by 4 mesh")
    _validate(packets, mesh, (1, 1, tokens, 1376), UINT)
    _validate(ends, mesh, (1, 16), UINT)
    _validate(indices, mesh, (capacity, 32), UINT)
    out = ttnn.empty(
        (1, 1, capacity * 32, 5120), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM
    )
    tensors = [packets, ends, indices, out]
    key = tensor_signature(tensors)
    cache = workspace(mesh).gathers
    if key in cache:
        ttnn.bringup.run_prepared(cache[key], tensors)
        return out
    cores = 120
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    rt = ttnn.RuntimeArgs()
    for i in range(cores):
        rt[i % 12][i // 12] = [i]
    common = [a.buffer_address() for a in tensors]
    args = [cores, *tensor_args(tensors)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "gather.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            config=cfg,
            runtime_args=rt,
            common_runtime_args=common,
            compile_time_args=args,
            defines=[("SIDE", str(side))],
        )
        for side, cfg in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()))
    ]
    # 64-byte limit, two 128-byte index pages, and double-buffered
    # source rows and destination tiles. Each BFP8_B tile is 17 x 64 B.
    pages = 1 + 2 * (2 + 2 * 32 * 17)
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=[circular_buffer(grid, i, pages, 64, UINT) for i in (0, 1)])
    where = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(7, 3))
    program = ttnn.MeshProgramDescriptor({where: desc})
    prepared = ttnn.bringup.prepare_program(program, tensors)
    if prepared.patch_count == len(tensors) * 2:
        cache[key] = prepared
        ttnn.bringup.run_prepared(prepared, tensors)
    else:
        ttnn.generic_op(tensors, program)
    return out
