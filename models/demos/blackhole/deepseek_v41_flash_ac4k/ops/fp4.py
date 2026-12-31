# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""AC4K indexer FP4 kernel selection and ties-to-even fallback for partial tiles."""

from pathlib import Path

import ttnn

_COMPUTE = Path(__file__).resolve().with_name("fp4_compute.cpp")


def fp4_compute_path(one_block):
    """Use the same AC4K ties-to-even kernel for the standalone and key-row programs."""
    return str(_COMPUTE), (("AC4K_ONE_BLOCK", "1"),) if one_block else ()


def fp4_fast(x):
    """fp4 (e2m1, per-32 e8m0 scale) quantise-dequantise of a bf16 tile tensor [..., 128]; same values as ``DSV41DecodeIndexer._fp4_blocks`` on the fp32 [N, 32] view."""
    sh = list(x.shape)
    outs = []
    for k in range(sh[3] // 32):
        xk = ttnn.slice(x, [0, 0, 0, 32 * k], sh[:3] + [32 * k + 32])
        amax = ttnn.typecast(ttnn.max(ttnn.abs(xk), dim=-1, keepdim=True), ttnn.float32)
        scale32 = ttnn.exp2(ttnn.ceil(ttnn.log2(ttnn.multiply(ttnn.clamp(amax, min=6 * 2.0**-126), 1.0 / 6.0))))
        scale = ttnn.typecast(scale32, ttnn.bfloat16)  # a power of two: exact in bf16
        y = ttnn.clamp(ttnn.divide(xk, scale), min=-6.0, max=6.0)
        mag = ttnn.abs(y)
        step = ttnn.add(ttnn.multiply(ttnn.ge(mag, 2.0), 0.5), ttnn.add(ttnn.multiply(ttnn.ge(mag, 4.0), 1.0), 0.5))
        t = ttnn.typecast(ttnn.divide(y, step), ttnn.float32)
        r = ttnn.typecast(ttnn.round(t), ttnn.bfloat16)
        outs.append(ttnn.multiply(ttnn.multiply(r, step), scale))
    return ttnn.concat(outs, dim=3)
