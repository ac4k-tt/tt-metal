# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the existing P views on CQ0 and publish a complete 40-layer handoff."""

from models.demos.blackhole.deepseek_v41_flash.tt import p_views
from models.demos.deepseek_v41_flash_d_p.tt import store_api

from ..ops.prefill_restore.keys import CAPACITY, KeyRestore
from ..ops.prefill_restore.kv import KVRestore
from ..ops.prefill_restore.window import LAYERS, WINDOW, WindowHandoff

OWNERS = (2, 8, 14, 20)
KV_PIECE = 32768
ALL_LAYERS = tuple(range(LAYERS))


def pieces(start, end, capacity):
    for lo in range(start, end, capacity):
        yield lo, min(lo + capacity, end)


class PagedValues(p_views.KVCache):
    """The store binds the user and uploads its stable page table before asking for the missing suffix."""

    def __init__(self, store):
        super().__init__(store)
        self._direct = KVRestore(store.md)

    def rebuild_iter(self, h, start=0):
        if h % 512 or start % 512 or set(self.buf) != set(OWNERS):
            yield from super().rebuild_iter(h, start)
            return
        pool, user = self.store.pool, self.store._bound().user
        targets = [self.buf[layer] for layer in OWNERS]
        # Preserve deferred scheduling: never enqueue the next piece on this yield.
        for index, (lo, hi) in enumerate(pieces(start, h, KV_PIECE), 1):
            self._direct(pool.pool, pool.page_table, targets, user, lo, hi)
            yield index


class PagedKeys(p_views.BlockKeyCache):
    """Move complete BFP8_B face rows into the active chunk grid without re-encoding their exponents."""

    def __init__(self, store, chunk_grid, max_seq):
        super().__init__(store, chunk_grid, max_seq)
        self._direct = KeyRestore(store.md, chunk_grid)

    def rebuild_iter(self, h, start=0):
        if h % 512 or start % 512 or set(self.buf) != set(OWNERS):
            yield from super().rebuild_iter(h, start)
            return
        user = self.store._bound().user
        keys = [self.store.owners[layer].k_cache for layer in OWNERS]
        targets = [self.buf[layer] for layer in OWNERS]
        for index, (lo, hi) in enumerate(pieces(start, h, CAPACITY), 1):
            self._direct(keys, targets, user, lo, hi)
            yield index


def ring_inputs(state, start, end, chunk):
    """Each 32-row source must still be live and owned by the expected rank."""
    if chunk not in (1024, 5120) or start is None or start % 32 or not WINDOW <= end - start <= chunk:
        return None
    local = chunk == 1024
    first = (end - WINDOW) // 32 * 32
    inputs = []
    for layer in ALL_LAYERS:
        ring = state.window[layer].ring
        if not ring.holds(first, end):
            return None
        for pos in range(first, end, 32):
            owner = ring.own[(pos // 32) % ring.BLOCKS]
            if owner != (None if local else (pos - start) // 160):
                return None
        inputs.append(ring.t)
    return inputs


def handoff(backend, request):
    store = backend.store
    if not (
        store_api.carry_batch_on()
        and store_api.carry_source() == "auto"
        and store.carry_all is not None
        and tuple(store.carry_layers) == ALL_LAYERS
    ):
        return False
    state = backend._state_of(request.slot, request.size)
    rings = ring_inputs(state, request.last_lo, request.total, request.size)
    if rings is None:
        return False
    if backend._window_transfer is None:
        backend._window_transfer = WindowHandoff(store.md)
    backend._window_transfer(rings, store.carry_all, request.last_lo, request.total, local=request.size == 1024)
    # The store owns the final layout, unused-slot zeroing, and visibility to Verify.
    store.put_carries(request.total, dict.fromkeys(ALL_LAYERS, "natural"))
    backend.stats["carries"] += LAYERS
    backend.stats["carry_natural"] = backend.stats.get("carry_natural", 0) + LAYERS
    return True
