# SPDX-License-Identifier: Apache-2.0
"""Per-round input preparation for the fixed addresses owned by Verify."""

import numpy as np
import torch
import ttnn

from .engram import row_wire
from .engram.device_rows import DeviceRows, stage_history


class RoundInputs:
    def __init__(self, md, graph, ws, tables, host_rows, pool, max_ctx):
        self.graph, self.pool, self.max_ctx = graph, pool, max_ctx
        self.ws = ws
        self.phrases = ttnn.allocate_tensor_on_device(
            ttnn.Shape(row_wire.shape(graph.rows)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        self.device_rows = DeviceRows(tables, graph.rows, ws.ctrl, self.phrases)
        self.hash = host_rows.engram.hash

    def lookback(self, starts):
        # These are views of the same CPU history that Prefill owns.
        b = self.graph.max_num_seqs
        positions = np.asarray(starts).reshape(b, 1) + np.arange(-3, 0)
        previous = self.hash.cache.numpy()[np.arange(b)[:, None], positions.clip(min=0)]
        previous[(positions < 0) | (previous == self.hash.DEAD)] = -1
        return torch.from_numpy(previous.reshape(4, self.graph.slots, 3))

    def commit(self, packed, accepted):
        """The proposed suffix must never become part of a subsequent n-gram."""
        b = self.graph.max_num_seqs
        ctrl = packed.numpy().reshape(4, self.graph.rows, 32)
        active = (ctrl[:, 1, 2:3] >> np.arange(self.graph.slots)) & 1
        committed = active.reshape(b) * (1 + accepted.numpy().reshape(b))
        users, offsets = (np.arange(6) < committed[:, None]).nonzero()
        ids, pos = (ctrl[:, i, 8 : 8 + self.graph.rows].reshape(b, 6)[users, offsets] for i in (1, 2))
        self.hash.cache.numpy()[users, pos] = self.hash.token_map.numpy()[ids]

    def stage(self, packed, counts, *, history=None):
        t, u = self.graph.rows, self.graph.slots
        positions = packed.numpy().reshape(4, t, 32)[:, 2]
        counts = counts.numpy()
        starts = np.where(counts > 0, positions[:, 8 : 8 + t : 6], 0)
        limits = positions[:, :u]
        ends = starts + np.where(limits > 0, limits, counts)
        if (ends > self.max_ctx).any():
            raise ValueError("active Verify rows exceed the service context")
        for key in np.flatnonzero(counts).tolist():
            group, slot = divmod(key, u)
            if ends[group, slot] > len(self.pool.allocs[group].pages.get(key, ())) * 128:
                raise ValueError(f"slot {key} does not own enough KV pages for this round")

        compressed = history is None
        if compressed:
            history = self.lookback(starts)
        else:
            if history.shape != (4, u, 3):
                raise ValueError("expected [4, U, 3] committed tokens, oldest first")
            # Only raw IDs reachable before an image marker enter the token map.
            if history.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected integer history IDs")
            prior = history.numpy()[..., ::-1]
            seen = (starts[..., None] > np.arange(3)) & (counts[..., None] > 0)
            used = seen & ((prior == -1).cumsum(-1) == 0)
            if (used & ((prior < 0) | (prior >= self.hash.token_map.numel()))).any():
                raise ValueError("History token outside vocabulary")
        stage_history(packed, counts, history, compressed=compressed)
