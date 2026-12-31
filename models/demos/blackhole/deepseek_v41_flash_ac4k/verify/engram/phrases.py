# SPDX-License-Identifier: Apache-2.0
"""Prepare both Engram layers before replay, with one fixed six-row region per slot."""

import numpy as np
import torch

LAYERS = (1, 14)


def _integers(value, shape):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "biu":
        raise ValueError(f"expected integer array of shape {shape}")
    return array.astype(np.int64, copy=False)


def valid_rows(active_mask, n_valid):
    """Return the physical indices of a TP8 group's live rows, in (slot, offset) order."""
    slots = len(active_mask)
    if slots not in (1, 2, 4):
        raise ValueError("expected 1, 2 or 4 slots")
    mask = _integers(active_mask, (slots,))
    lengths = _integers(n_valid, (slots,))
    if np.any((mask != 0) & (mask != 1)) or not any(np.array_equal(lengths, mask * n) for n in (4, 6)):
        raise ValueError("each active slot needs K+1 rows for the same K=3/5, each idle slot needs zero")
    return torch.from_numpy(np.flatnonzero(np.arange(6) < lengths[:, None]))


class PhraseInput:
    """One group, one reusable upload buffer. Release or finish uploading it before the next prepare."""

    def __init__(self, slots, state, gather):
        if slots not in (1, 2, 4):
            raise ValueError("expected 1, 2 or 4 slots")
        self.slots = slots
        self.token_map = np.asarray(state.token_map, dtype=np.int64)
        self.pad = int(state.pad_id)
        self.mult = _integers(state.multipliers, (2, 4))
        self.primes = _integers(state.primes, (2, 3, 8))
        self.offsets = _integers(state.offsets, (2, 24))
        self.gather = gather
        self.ids = torch.empty((slots * 6, 2, 24), dtype=torch.long)
        self.rows = torch.empty((slots * 6, 12288), dtype=torch.bfloat16)
        self._packed = self.rows.view(torch.int16).numpy().reshape(-1, 2, 6144)

    @classmethod
    def from_host_rows(cls, slots, host_rows):
        """Share the service's HostEngramRows tables and hash parameters, never its mutable cache."""
        if tuple(host_rows.engram.mods[lid].layer_hash_index for lid in LAYERS) != (0, 1):
            raise ValueError("expected L1 and L14 in checkpoint hash order")

        def gather(ids):
            return host_rows.rows_all(ids[:, None], LAYERS)

        return cls(slots, host_rows.engram.hash, gather)

    def prepare(self, tokens, starts, history, active_mask, n_valid, *, compressed_history=False):
        """Return BF16 [6U,12288] in L1,L14 order and expose the corresponding [6U,2,24] ids.

        Provide raw token IDs [U,6], absolute starts [U] and the three most recent *committed*
        tokens [U,3], oldest first and right aligned. For an existing NgramHashState cache, pass
        its already compressed three entries with compressed_history=True. A -1 marks DEAD.
        Unused history, inactive slots and rejected proposals are never read from the tables.
        """
        u = self.slots
        live = valid_rows(_integers(active_mask, (u,)), n_valid).numpy()
        block = _integers(tokens, (u, 6))
        prefix = _integers(history, (u, 3))
        start = _integers(starts, (u,))
        self.ids.numpy().fill(-1)
        self._packed.fill(0)
        if not live.size:
            return self.rows

        slot, q = divmod(live, 6)
        if np.any(start[slot] < 0):
            raise ValueError("negative start for an active slot")
        shift = np.arange(4)
        index = q[:, None] + 3 - shift
        raw = np.concatenate((prefix, block), axis=1)[slot[:, None], index]
        blocked = np.logical_or.accumulate((start[slot, None] + q[:, None] < shift) | (raw == -1), axis=1)
        mapped = (~blocked) & ((index >= 3) if compressed_history else True)
        if np.any(raw[mapped] < 0) or np.any(raw[mapped] >= self.token_map.size):
            raise ValueError("token ID outside vocabulary")
        raw[mapped] = self.token_map[raw[mapped]]
        raw[blocked] = self.pad
        # The gather above makes a private array. No proposed suffix can enter committed history.
        roll = np.bitwise_xor.accumulate(raw[:, None, :] * self.mult, axis=-1)
        ids = (roll[:, :, 1:, None] % self.primes).reshape(-1, 2, 24) + self.offsets
        self.ids.numpy()[live] = ids
        parts = self.gather(torch.from_numpy(ids))
        for i, lid in enumerate(LAYERS):
            part = parts[lid]
            if part.shape != (live.size, 1, 6144) or part.dtype != torch.bfloat16:
                raise ValueError(f"invalid Engram rows for layer {lid}")
            self._packed[live, i] = part[:, 0].view(torch.int16).numpy()
        return self.rows
