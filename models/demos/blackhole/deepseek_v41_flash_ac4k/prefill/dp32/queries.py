# SPDX-License-Identifier: Apache-2.0
"""The live query interval for first-token logits with a shared compressed history."""

from dataclasses import dataclass

import torch

import ttnn

from ...ops.moe.ep32.routing import STRIPE, LastStripe
from ...ops.prefill_gather.pages import transfer


def stripe_lengths(lengths, index):
    """An original stripe and the same stripe at the end of a shifted interval."""
    count = (lengths - index * STRIPE).clamp(0, STRIPE)
    limit = (lengths - 1) % STRIPE + 1
    values = torch.zeros((len(lengths), 1, 16), dtype=torch.int32)
    values[:, 0, 0] = count
    values[:, 0, 1] = torch.minimum(count, limit)
    return values


def positions(lengths, depth):
    """Word zero selects the head row. Word j starts the last j aligned windows."""
    result = torch.zeros((len(lengths), 1, 64), dtype=torch.int32)
    last = (lengths - 1).clamp_min(0)
    result[:, 0, 0] = last
    end = (last // STRIPE + 1) * STRIPE
    spans = torch.arange(1, depth + 1, dtype=torch.int32) * STRIPE
    result[:, 0, 1 : depth + 1] = (end[:, None] - spans).clamp_min(0)
    return result


@dataclass(frozen=True)
class QueryWindow:
    """One window per remaining layer covers the transitive 127-row lookback.

    No new compressed entries are derived from any of these layer outputs.
    Keep the full KV, index and residual coordinates. The positions are read
    from the replay input, independently on each rank.
    """

    rows: int
    positions: ttnn.Tensor

    def stripes(self, valid):
        n = self.rows // STRIPE
        # With a shifted start, all earlier strips in this interval must be
        # full. Without a shift the original per-strip counts already apply.
        return [*valid[: n - 1], LastStripe(valid[n - 1])]

    def _copy(self, full, part, restore):
        # Each head has a contiguous run of rows. Transfer whole native
        # pages and leave the exact input and output formats unchanged.
        if full.dtype != part.dtype or full.layout != part.layout:
            raise ValueError("Query transfer must preserve dtype and layout")
        if full.layout == ttnn.TILE_LAYOUT:
            pages = (full.shape[-1] + 31) // 32 * (STRIPE // 32)
            size = int(ttnn.tile_size(full.dtype))
        else:
            pages = STRIPE
            size = full.shape[-1] * full.element_size()
        tensors = ([part, full] if restore else [full, part]) + [self.positions]
        args = (pages, full.shape[1], full.shape[2], self.rows, size, int(restore))
        transfer("query_pages", tensors, args, 512)
        return tensors[1]

    def select(self, x):
        part = ttnn.empty(
            [1, x.shape[1], self.rows, x.shape[-1]],
            dtype=x.dtype,
            layout=x.layout,
            device=x.device(),
            memory_config=x.memory_config(),
        )
        return self._copy(x, part, False)

    def scatter_indices(self, values, full_rows):
        # Later layers consume a nested interval of these indices, using
        # their own absolute row offsets. No row outside this range is read.
        full = ttnn.empty(
            [1, 1, full_rows, values.shape[-1]],
            device=values.device(),
            dtype=values.dtype,
            layout=values.layout,
            memory_config=values.memory_config(),
        )
        return self._copy(full, values, True)

    def restore(self, consumed_input, output):
        # Only the selected rows have consumers. The original input is dead,
        # so no additional full-width scratch buffer is needed.
        return self._copy(consumed_input, output, True)
