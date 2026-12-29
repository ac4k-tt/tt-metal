# SPDX-License-Identifier: Apache-2.0
"""Read one APC block and write four independent Prefill tails to resident Decode state."""

from operator import index

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import p_apc, p_store, p_tail
from models.demos.deepseek_v41_flash_d_p.tt.indirect import TABLE_WORDS, Ind

from .schedule import GROUPS, WIDTH

TP = 8
PREFIX = p_apc.GRID


def supports_hit(m, total):
    """All attention sources need an exact, replicated prefix after restore_keys."""
    import ttnn

    if not p_store.WINDOW <= total - PREFIX <= WIDTH or m.state.pool.pool.dtype != ttnn.fp8_e4m3:
        return False
    if any(layer in m.state.attention and layer not in m.state.key_owners for layer in p_store.SRC_RATIO):
        return False
    for layer, ix in m.state.key_owners.items():
        ratio = p_store.SRC_RATIO.get(layer)
        if ratio is None or ix.ratio != ratio:
            return False
        # The raw page copy needs whole tile rows. The usual sharded cache
        # alone is insufficient because its keys are striped across columns.
        slabs = [(ix.k_cache, TP if ix.cs else 1)]
        if ix.cs:
            slabs.append((getattr(ix, "k_head", None), 1))
        for slab, columns in slabs:
            if slab is None or slab.dtype != ttnn.bfloat8_b or slab.layout != ttnn.TILE_LAYOUT:
                return False
            rows = int(slab.shape[2])
            if tuple(slab.shape) != (m.U, 1, rows, p_store.KEY_DIM) or rows % 32 or rows * columns < total // ratio:
                return False
        if ix.cs and (p_apc.head_entries(ix, total) < PREFIX // ratio or int(ix.k_head.shape[2]) != ix.n_head):
            return False
    return True


def _tables(m, users, lengths, start=0, *, hit=False):
    """Lengths count suffix tokens. The head reads relative rows, Decode reads absolute positions."""
    start = index(start)
    if start not in (0, PREFIX):
        raise ValueError("Expected a cold prompt or one restored APC block")
    users, lengths = list(users), list(lengths)
    if not users and not lengths:
        users, lengths = [None] * GROUPS, [0] * GROUPS
    if len(users) != GROUPS or len(lengths) != GROUPS:
        raise ValueError("Expected one user and length per TP8 group")
    ring = m.state.pool.ring_rows
    last = torch.zeros(GROUPS, TABLE_WORDS, dtype=torch.int32)
    tables = {
        "last": last,
        "ring": torch.full((GROUPS, WIDTH), p_store.SKIP, dtype=torch.int32),
        "zero": torch.full((GROUPS, ring), p_store.SKIP, dtype=torch.int32),
    }
    lens = torch.zeros(GROUPS * m.U, dtype=torch.long)
    for group, (user, length) in enumerate(zip(users, lengths, strict=True)):
        n = index(length)
        if user is None:
            if n:
                raise ValueError("An idle group must have zero length")
            continue
        b = index(user)
        minimum = p_store.WINDOW if start else 1
        if b // m.U != group or not minimum <= n <= WIDTH:
            raise ValueError(f"Invalid user or length for TP8 group {group}")
        slot = b % m.U
        lens[b] = start + n
        # The head reads words 0 and 1. Projection also needs the in-group
        # Decode slot and the number of rows to copy (zero for idle groups).
        last[group, :4] = torch.tensor([n - 1, (n - 1) % 32, slot, 1])
        kept, clear = p_store.ring_ids(start + n, ring)
        tables["ring"][group, max(0, n - p_store.WINDOW) : n] = kept[kept >= 0].int() + slot * ring
        tables["zero"][group] = torch.where(clear >= 0, clear + slot * ring, clear)
    pages = [p_store.user_page_row(m.state.pool, b) if b is not None else None for b in users]
    for ratio in set(p_store.SRC_RATIO.values()):
        valid = [index(n) // ratio for n in lengths]
        tables["lat", ratio] = torch.stack(
            [
                p_store.pool_row_ids(page, ratio, start // ratio, WIDTH // ratio, count)
                for page, count in zip(pages, valid, strict=True)
            ]
        )
        if start or hit:
            # Both graphs update the same fixed-address tables. An idle
            # group, including trace capture, must never read a user's pages.
            tables["prefix", ratio] = torch.stack(
                [
                    p_store.pool_row_ids(page, ratio, 0, PREFIX // ratio, start // ratio if page is not None else 0)
                    for page in pages
                ]
            )
        # Column-sharded keys take 32 entries per column, including at
        # ratio two. Zero the trailing rows before quantizing a partial tile.
        last[:, 2 + 2 * ratio] = torch.tensor(valid)
        last[:, 3 + 2 * ratio] = WIDTH - torch.tensor(valid)
    for layer, ix in m.state.key_owners.items():
        plans = [
            p_store.key_plan(ix, b % m.U if b is not None else 0, start // ix.ratio, WIDTH, index(n) // ix.ratio, TP)
            for b, n in zip(users, lengths, strict=True)
        ]
        for kind in ("cs", "nat"):
            if plans[0][kind] is not None:
                tables[layer, kind] = torch.stack([plan[kind][0] for plan in plans])
    if m.state.sink.taps is not None:
        tables["taps"] = m.state.sink.taps.host_ids(start, WIDTH, 1, lambda r, u: users[r], lens)
    return tables


class DpSink:
    """One 256-row tail per TP8 group, with shared Decode pages and weights.

    The caller admits the active users and synchronizes their page tables before
    update. All activation tensors are borrowed. No graph operation reads host
    lengths, modifies a binding or updates the host's tap_n.
    """

    def __init__(self, m, width=WIDTH, hit=False):
        import ttnn

        if width != WIDTH or tuple(m.md.shape) != (GROUPS, TP):
            raise ValueError("Expected four TP8 groups of 256 rows")
        self.m, self.width = m, width
        self.hit = hit
        self.halos = {}
        if hit:
            # P's shared contiguous restore scratch is overwritten by the
            # next part. Keep all A and B layers alive until attention reads them.
            for layer in m.state.attention:
                self.halos[layer] = ttnn.zeros(
                    [1, 1, p_store.WINDOW, 512], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=m.md
                )
        # Reuse the release's conversion LUT, exact Key quantizer and raw
        # slab copies. This store never binds or changes the SP4 views.
        self.store = p_store.PagedPStore(m, chunk_sizes=())
        if any(ix.cs for ix in m.state.key_owners.values()):
            self.store._emb[width] = self.store._upload(p_store.deinterleave_ids(width, TP), (None, 1))
        if m.state.key_owners:
            shape = [1, 1, width, p_store.KEY_DIM]
            self._empty = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=m.md)
            self._keys = ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, m.md, ttnn.DRAM_MEMORY_CONFIG
            )
        self._copies = {}
        self._ids = {name: self.store._upload(ids, (0, None)) for name, ids in _tables(m, [], [], hit=hit).items()}
        self.last_idx = self._ids["last"]

    def update(self, users, lengths, start=0):
        """Refresh fixed-address tables. Empty lists select an all-idle replay."""
        import ttnn

        if start and not self.hit:
            raise ValueError("DP4 APC prefix buffers were not allocated")
        tables = _tables(self.m, users, lengths, start, hit=self.hit)
        for name, ids in tables.items():
            ttnn.copy_host_to_device_tensor(self.store._host(ids, (0, None)), self._ids[name])

    def load_history(self, layer, out):
        """Copy the original compressed FP8 bytes. The suffix in out is untouched."""
        import ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import gather_raw

        ratio = p_store.SRC_RATIO[layer]
        rows = PREFIX // ratio
        assert self.hit and out.layout == ttnn.ROW_MAJOR_LAYOUT and out.dtype == ttnn.fp8_e4m3
        assert int(out.shape[-1]) == 512 and int(out.shape[-2]) >= rows
        gather_raw(self.m.state.pool.pool, self._ids["prefix", ratio], out, rows, base_row=p_store.SRC_OFF[layer])

    def load_keys(self, layer, out):
        """Copy natural-order bfloat8_b tiles without recomputing or requantizing them."""
        import ttnn

        ix = self.m.state.key_owners[layer]
        src = ix.k_head if ix.cs else ix.k_cache
        rows = PREFIX // ix.ratio
        assert self.hit and out.layout == ttnn.TILE_LAYOUT and out.dtype == ttnn.bfloat8_b
        assert int(out.shape[-1]) == p_store.KEY_DIM and int(out.shape[-2]) >= rows
        stride = int(src.shape[2]) // 32 * p_store.TILES_W
        self._copy(src, out, Ind(2, mul=stride), 0, Ind(3, mul=rows // 32 * p_store.TILES_W))

    def _copy(self, src, dst, start, offset, count):
        from models.demos.deepseek_v41_flash_d_p.tt import page_copy

        key = page_copy._geo(src), page_copy._geo(dst)
        if key not in self._copies:
            self._copies[key] = page_copy.PageCopy(self.m.md, src, dst, table=self.last_idx)
        self._copies[key](src, dst, start, offset, count)

    def _scatter(self, src, ids, base):
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_scatter_rows

        pool, lut = self.m.state.pool.pool, self.store._lut
        if lut is not None:
            p_store.scatter_lut(pool, src, ids, lut, base_offset=base)
        else:
            paged_scatter_rows(pool, src, ids, n_cores=64, base_offset=base)

    def window(self, layer, kv_tile):
        """Keep the last 128 real rows and clear only this request's other ring slots."""
        import ttnn

        assert tuple(kv_tile.shape) == (1, 1, self.width, 512) and kv_tile.layout == ttnn.TILE_LAYOUT
        base = self.m.state.pool.ring_base(self.m.state.attention[layer].ring_slot)
        rows = ttnn.to_layout(kv_tile, ttnn.ROW_MAJOR_LAYOUT)
        self._scatter(rows, self._ids["ring"], base)
        ttnn.deallocate(rows)
        self._scatter(self.store._zeros, self._ids["zero"], base)

    def compressed(self, layer, ckv, k):
        """Write complete groups of compressed latents and their unquantized RoPE keys."""
        import ttnn

        ratio = p_store.SRC_RATIO[layer]
        assert tuple(ckv.shape) == (1, 1, self.width // ratio, 512) and ckv.layout == ttnn.TILE_LAYOUT
        rows = ttnn.to_layout(ckv, ttnn.ROW_MAJOR_LAYOUT)
        self._scatter(rows, self._ids["lat", ratio], p_store.SRC_OFF[layer])
        ttnn.deallocate(rows)
        ix = self.m.state.key_owners.get(layer)
        if ix is None:
            return
        assert tuple(k.shape) == (1, 1, self.width // ratio, p_store.KEY_DIM)
        assert k.dtype == ttnn.bfloat16 and k.layout == ttnn.TILE_LAYOUT
        keys = ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT)
        count, padding = Ind(2 + 2 * ratio), Ind(3 + 2 * ratio)
        self._copy(keys, self._keys, 0, 0, count)
        self._copy(self._empty, self._keys, 0, count, padding)
        ttnn.deallocate(keys)
        tabs = {"target_nat": "k_head" if ix.cs else "k_cache"}
        for kind in ("cs", "nat"):
            ids = self._ids.get((layer, kind))
            tabs[kind] = (ids, 0) if ids is not None else None
        self.store._key_ops(ix, self._keys, self.width, tabs)

    def projection(self, layer, p):
        """Move the last [KV | score] row without doing arithmetic on other users."""
        import ttnn

        if layer not in p_tail.PREV_CS_LAYERS:
            return
        assert tuple(p.shape) == (1, 1, self.width, 1024) and p.dtype == ttnn.float32
        prev = self.m.state.attention[layer].prev_cs
        src = ttnn.to_layout(p, ttnn.ROW_MAJOR_LAYOUT)
        rows = ttnn.to_layout(prev, ttnn.ROW_MAJOR_LAYOUT)
        self._copy(src, rows, Ind(0), Ind(2), Ind(3))
        updated = ttnn.to_layout(rows, ttnn.TILE_LAYOUT)
        ttnn.copy(updated, prev)
        self.store._free((src, rows, updated), keep=(p, prev))

    def layer_in(self, layer, h):
        """Average the four streams in FP32, then gather the eight 32-row shards."""
        import ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt.prefill_layer import PkList

        taps = self.m.state.sink.taps
        if taps is None or layer not in p_tail.TAP_LAYERS:
            return
        assert tuple(h.streams.shape) == (1, 1, self.width // TP, 4 * 5120)
        x = ttnn.typecast(h.streams, ttnn.float32) if h.streams.dtype != ttnn.float32 else h.streams
        taps.write(p_tail.TAP_LAYERS.index(layer), PkList([x]), self.m.mc, self.m.ccl, True, self._ids["taps"])
        if x is not h.streams:
            ttnn.deallocate(x)
