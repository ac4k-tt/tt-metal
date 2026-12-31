# SPDX-License-Identifier: Apache-2.0
"""One wire record carries the native expert input and the six choices.

BFP8_B exponents are shared across 16 adjacent columns, independently
of the other rows of a tile. Convert only once, before the row permutation.
"""

from ...prefill_gather.pages import transfer
from .program import DIR, buffer, run
from .projection import BF8, BF16, U32

# Five groups, each with 64 shared exponents and 1,024 magnitudes.
BLOCKS = 5
WORDS = (64 + BLOCKS * 1088) // 4


def pack(x, info):
    rows = int(x.shape[2])
    out = buffer(x.device(), (1, 1, rows, WORDS), U32)
    # Pack-only work uses the same BF16 -> BFP8_B hardware conversion
    # as the input tilizer. There is no multiplication or accumulation.
    run(
        "activation",
        [x, info, out],
        [rows],
        [(0, 64, 2048, BF16), (1, 64, 64, U32), (2, 32, 1088, BF8), (16, 64, 1088, BF8)],
        grid=(12, 10),
        fp32=False,
    )
    return out


def headers(table):
    rows = int(table.shape[2])
    out = buffer(table.device(), (1, 1, rows, 16), U32)
    transfer(str(DIR / "route_headers"), [table, out], (rows, 4 * WORDS), (rows + 239) // 240)
    return out


def place(table, ends, order):
    """Rebuild assigned tiles without rounding any magnitude a second time."""
    capacity = int(order.shape[0]) * 32
    out = buffer(table.device(), (1, 1, capacity, 5120), BF8, True)
    # Three 64-byte control lines, one input stripe and one tiled stripe.
    pages = 3 + 2 * (32 * 1088 // 64)
    transfer(str(DIR / "assigned_rows"), [table, ends, order, out], (), pages)
    return out
