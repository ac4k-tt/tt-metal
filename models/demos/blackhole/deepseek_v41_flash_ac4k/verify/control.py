# SPDX-License-Identifier: Apache-2.0
import numpy as np


class SlotControl:
    """Pinned logical slot order. The CPU tensor is reused for all four DP groups."""

    def __init__(self, graph):
        import torch

        self.graph = graph
        self.steps = np.arange(6, dtype=np.int32)
        self.data = torch.zeros((4 * graph.rows, 32), dtype=torch.int32)

    def update(self, k, masks, tokens, positions, *, offered_rows=None):
        import torch

        from .l0.verify_l0 import pack_slot_pages

        counts = np.asarray(self.graph.plan(k, masks), dtype=np.int32)
        expected = (4, self.graph.slots, 6)
        for value in (tokens, positions):
            if value.shape != expected or value.dtype not in (torch.int32, torch.int64) or value.device.type != "cpu":
                raise ValueError(f"expected integer inputs {expected}")
        tokens, positions = tokens.numpy(), positions.numpy()
        live = counts
        if offered_rows is not None:
            live = np.asarray(offered_rows, dtype=np.int32).reshape(counts.shape)
            if ((live < 0) | (live > counts) | ((live > 0) != (counts > 0))).any():
                raise ValueError("slot offer does not fit the selected Verify block")
        active = self.steps < live[..., None]
        ids, pos = tokens[active], positions[active]
        if ((ids < 0) | (ids >= 129280) | (pos < 0) | (pos >= 1048576)).any():
            raise ValueError("out-of-range live ID or position")
        if ((np.diff(positions, axis=-1) != 1) & active[..., 1:]).any():
            raise ValueError("nonconsecutive positions")
        # The math kernels always see four or six rows. Fill only the
        # unused suffix inside that width with safe embedding and RoPE inputs.
        truncated = live < counts
        if truncated.any():
            pad = ~active & (self.steps < counts[..., None])
            tokens = np.where(pad, 0, tokens)
            last = positions[..., :1] + (live - 1)[..., None]
            positions = np.where(pad, last, positions)
        # Graph.plan validated the mask and widths. The live positions are
        # consecutive and the safe suffix repeats the last position, so the
        # full block always fits the L0 window. Avoid checking both twice.
        pages = self.data.numpy().reshape(4, self.graph.rows, 32)
        pack_slot_pages(pages, masks, counts, counts, tokens, positions)
        # Four nibbles describe all EP sources, including those outside the local group.
        pages[:, 1, 0] = ((k + 1) << 16) | sum(mask << (4 * g) for g, mask in enumerate(masks))
        # Reset state-write limits even when reusing a previously trimmed slot.
        limits = pages[:, 2, : self.graph.slots]
        limits[...] = np.where(truncated, live, 0)
        return torch.from_numpy(counts)
