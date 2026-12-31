# SPDX-License-Identifier: Apache-2.0
"""Layer-specific mHC register constants for attention and FFN."""

import math

import torch


def register_constants(base, scale, *, compact=False, eps=1e-6):
    """Pack FP32 projection scales, bias, transposed gates and the sum-of-squares selector."""
    if base.numel() != 24 or scale.numel() != 3:
        raise ValueError("mHC needs 24 biases and three scales")
    tiles = torch.zeros(5, 32, 32, dtype=torch.float32)
    weight, bias, offset, factor, select_ss = tiles
    # The four logical rows occupy even rows 0, 2, 4, 6 before transpose.
    weight[:8, :24] = scale.float().flatten().repeat_interleave(torch.tensor([4, 4, 16])) * math.sqrt(20480)
    bias[:8, :24] = base.float().flatten()
    # After transpose the first eight rows contain the pre and post gates.
    offset[:4, :8] = eps
    factor[:4, :8] = 1
    factor[4:8, :8] = 2
    select_ss[24, :] = 1
    if not compact:
        return tiles
    # AttnFront stages only the active face rows in its shared L1 mailbox.
    parts = [v[:8, c : c + 16].flatten() for v in (weight, bias) for c in (0, 16)]
    parts += [v[:8, :16].flatten() for v in (offset, factor)]
    parts.append(torch.nn.functional.pad(select_ss[24], (0, 96)))
    return torch.stack(parts)
