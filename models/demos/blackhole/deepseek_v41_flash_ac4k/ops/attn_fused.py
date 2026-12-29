# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.attn_fused import _crs, _kernel
from models.demos.blackhole.deepseek_v41_flash.tt.attn_fused import flag as flag
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash


def rope_inplace_bf16_product(x, c, s, users):
    """Rotate tiled attention heads in place with a BF16 boundary after x * cos."""
    assert x.dtype == c.dtype == s.dtype == ttnn.bfloat16
    assert x.layout == c.layout == s.layout == ttnn.TILE_LAYOUT
    assert x.shape[1] == users and x.padded_shape[-2] == 32 and x.shape[-1] == 512
    grid = x.device().compute_with_storage_grid_size()
    assert 2 * users <= grid.x * grid.y
    coords = [(i % grid.x, i // grid.x) for i in range(2 * users)]
    cores = _crs(coords)
    args = ttnn.RuntimeArgs()
    for index, (cx, cy) in enumerate(coords):
        args[cx][cy] = [index]

    X, COS, SWAP, SIN, OUT, PRODUCT = range(6)
    cbs = [_cb(cores, index, 1, 2048, ttnn.bfloat16) for index in range(6)]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).resolve().parent / "attn_kernels/rope_bf16_product_reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[X, COS, SWAP, SIN] + _acc(x) + _acc(c) + _acc(s),
        runtime_args=args,
        common_runtime_args=[x.buffer_address(), c.buffer_address(), s.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = _kernel(
        "rope_writer.cpp", cores, [OUT, 16] + _acc(x), args, ttnn.WriterConfigDescriptor(), [x.buffer_address()],
    )
    compute = _kernel(
        "../ol_kernels/qpost2_compute.cpp", cores, [X, COS, OUT, 0, SWAP, SIN, 0, PRODUCT], ttnn.RuntimeArgs(),
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False), [],
    )
    program = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    program.custom_program_hash = _hash(0xA74, users, tuple(_acc(x)), tuple(_acc(c)), tuple(_acc(s)))
    ttnn.generic_op([c, s, x], program)
    return x
