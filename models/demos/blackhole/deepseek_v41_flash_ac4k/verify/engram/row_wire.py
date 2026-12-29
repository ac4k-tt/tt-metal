# SPDX-License-Identifier: Apache-2.0
"""Lossless transfer of BF16 Engram rows.

A sign bit and a biased magnitude fit in nine bits.
Three codes share a positive, normal FP32 container. The high bit in
position 30 guards the payload on the Unpack -> FP32 DST path.
"""

import torch

from ...config import residual_rows


def shape(t):
    if t not in (6, 12, 24):
        raise ValueError("expected one, two or four six-row slots")
    return (96, 512 * (residual_rows(t) // 12))


def encode(rows):
    t = rows.shape[0]
    if rows.shape != (t, 12288) or rows.dtype != torch.bfloat16:
        raise ValueError("expected physical BF16 rows")
    output = shape(t)
    raw = rows.view(torch.int16).int()
    mag = raw & 0x7FFF
    if ((mag & 15) != 0).any() or ((mag != 0) & ((mag < 105 * 128) | (mag >= 136 * 128))).any():
        raise ValueError("input is outside lossless Engram encoding")
    code = ((raw >> 7) & 256) | torch.where(mag == 0, 0, (mag >> 4) - 104 * 8)
    # Three bands of four positions each. In device tile order, one SFPU
    # vector covers a four-row, eight-column parity slice of a 4x16 face.
    if t == 6:
        code = torch.nn.functional.pad(code, (0, 0, 0, 6))
    lo, mid, hi = code.reshape(-1, 3, 4, 96, 8, 16).unbind(1)
    words = (1 << 30) | lo | (mid << 9) | (hi << 18)
    return words.permute(2, 0, 3, 1, 4).contiguous().view(torch.float32).reshape(output)
