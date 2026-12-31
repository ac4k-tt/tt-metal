# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Draft ring positions and RoPE views for one resident proposal graph."""

import copy
import os

import torch

import ttnn

from ..upstream.flash.tt import draft_fused as _DF
from ..upstream.flash.tt.attention import HEAD_DIM, NH, WINDOW
from ..upstream.flash.tt.rope_compact import CompactRope, compact_enabled
from . import BLOCK, L_D, RING


def draft_mask(P):
    """[P, L_D] frontier mask of the draft block: row f opens the ring slots of positions f-WINDOW+1..f (slot = pos % RING, positions >= 0) and the BLOCK block slots.
    Vectorised form of the per-position loop (identical values; the loop took ~13 min of host time at a 1M build)."""
    f = torch.arange(P).reshape(P, 1)
    d = (f - torch.arange(RING).reshape(1, RING)) % RING
    mask = torch.full((P, L_D), -1e9)
    mask[:, :RING] = torch.where((d <= WINDOW - 1) & (f - d >= 0), 0.0, -1e9)
    mask[:, RING : RING + BLOCK] = 0.0
    return mask


class DraftState:
    """Position tables of the drafter: RoPE rows (plain RoPE, theta 10000), ring slot of a verify position, frontier mask of the draft block."""

    def __init__(self, md, attn, U, n, max_pos=256, share_rope=None):
        """``share_rope``: the step-state tables ``{"C", "S"}`` of the decode model's window-only layers (plain RoPE, theta 10000: the drafter's ``rope_freqs(0, max_pos)``), same ``max_pos``: used
        instead of two more [max_pos, 512] bf16 tables (replicated on every device: 2 KiB / position); the negated sine is taken from the gathered rows (no third table).
        """
        self.md, self.U, self.n = md, U, n
        self.T_d, self.T_v = BLOCK * U, U * n
        self.attn = attn
        P = max_pos
        pos = torch.arange(P)
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t: ttnn.from_torch(
            t.to(torch.bfloat16).contiguous(),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.t = {"ring": up((pos % RING).reshape(P, 1) * torch.ones(1, 32))}
        self.rope = None
        if (
            share_rope is not None and getattr(share_rope, "rope", None) is not None
        ):  # compact tables of the decode model's window kind (tt/rope_compact.py)
            self.rope = share_rope.rope
        elif share_rope is not None:
            self.t["C"], self.t["S"] = share_rope.t["C"], share_rope.t["S"]
        else:
            c, s = attn._rope_inputs(pos)
            if compact_enabled():
                self.rope = CompactRope(md, c, s)
            else:
                self.t["C"], self.t["S"] = up(c), up(s)
        self.t["mask"] = up(draft_mask(P))
        fl = lambda v, T: ttnn.from_torch(
            v.float().reshape(1, 1, 1, T),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.off_d = fl(torch.arange(self.T_d) // U + 1, self.T_d)  # query position = f + 1 + i
        self._fl = fl
        self._fl_n = lambda n_, T_: ttnn.from_torch(  # [1,1,n,T]: row j = (row index % n == j)
            torch.stack([(torch.arange(T_) % n_ == j) for j in range(n_)]).float().reshape(1, 1, n_, T_),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.jmask = [fl((torch.arange(self.T_v) % n == j), self.T_v) for j in range(n)]
        self.jmask_all = self._fl_n(n, self.T_v)

    def view_users(self, Ub, attn):
        """Shallow copy for Ub users per mesh row (position tables shared; own row-count dependent vectors)."""
        v = copy.copy(self)
        v.U, v.attn = Ub, attn
        v.T_d, v.T_v = BLOCK * Ub, Ub * self.n
        v.off_d = self._fl(torch.arange(v.T_d) // Ub + 1, v.T_d)
        v.jmask = [self._fl((torch.arange(v.T_v) % self.n == j), v.T_v) for j in range(self.n)]
        v.jmask_all = self._fl_n(self.n, v.T_v)
        return v

    def view_n(self, n):
        """Shallow copy for another verify block size n (position tables shared, own per-j masks)."""
        v = copy.copy(self)
        v.n, v.T_v = n, self.U * n
        v.jmask = [self._fl((torch.arange(v.T_v) % n == j), v.T_v) for j in range(n)]
        v.jmask_all = self._fl_n(n, v.T_v)
        return v

    def _rows(self, name, idx, shape):
        if self.rope is not None and name in ("C", "S"):
            return self.rope.gather(name, idx, shape)
        return ttnn.to_layout(
            ttnn.reshape(ttnn.embedding(idx, self.t[name], layout=ttnn.ROW_MAJOR_LAYOUT), shape), ttnn.TILE_LAYOUT
        )

    def _gather(self, pos, T):
        idx = ttnn.typecast(ttnn.reshape(pos, [T, 1]), ttnn.uint32)
        if self.rope is not None:  # compact tables: one lookup for cos and sin
            ((c, sn),) = self.rope.lookup([idx])
            sh = self.rope.full("S", sn, [1, T, 1, HEAD_DIM])
            return {"Ch": self.rope.full("C", c, [1, T, 1, HEAD_DIM]), "Sh": sh, "nSh": ttnn.neg(sh)}, idx
        sh = self._rows("S", idx, [1, T, 1, HEAD_DIM])
        return {"Ch": self._rows("C", idx, [1, T, 1, HEAD_DIM]), "Sh": sh, "nSh": ttnn.neg(sh)}, idx

    def build_both(self, pos_v, f_rows):
        """``build_verify(pos_v)`` and ``build_draft(f_rows)`` with ONE batched compact-RoPE lookup for the two position sets (a column-sharded table costs ~100 us per lookup:
        gather + all-gather + sum). -> (st_v, st_d); identical tensors to the two separate calls."""
        if self.rope is None:
            return self.build_verify(pos_v), self.build_draft(f_rows)
        Tv, Td = self.T_v, self.T_d
        if _DF.flag("DSV41_DRAFT_STATEFUSE") and not self.rope.sharded:
            return _DF.draft_state(
                self.rope.t["C"], self.rope.t["S"], self.t["mask"], pos_v, f_rows, self.U, self.n, NH, RING
            )
        q = self._draft_pos(f_rows)
        idx_v = ttnn.typecast(ttnn.reshape(pos_v, [Tv, 1]), ttnn.uint32)
        idx_d = ttnn.typecast(ttnn.reshape(q, [Td, 1]), ttnn.uint32)
        if _DF.flag("DSV41_DRAFT_ROPEROWS") and not self.rope.sharded:
            st = [
                dict(zip(("Ch", "Sh", "nSh"), o))
                for o in _DF.rope_rows(self.rope.t["C"], self.rope.t["S"], [idx_v, idx_d])
            ]
            return self._finish_verify(st[0], idx_v), self._finish_draft(st[1], f_rows)
        (cv, sv), (cd, sd) = self.rope.lookup([idx_v, idx_d])
        st = []
        for T, c, sn in ((Tv, cv, sv), (Td, cd, sd)):
            sh = self.rope.full("S", sn, [1, T, 1, HEAD_DIM])
            st.append({"Ch": self.rope.full("C", c, [1, T, 1, HEAD_DIM]), "Sh": sh, "nSh": ttnn.neg(sh)})
        return self._finish_verify(st[0], idx_v), self._finish_draft(st[1], f_rows)

    def _draft_pos(self, f_rows):
        T = self.T_d
        ftile = ttnn.typecast(ttnn.to_layout(ttnn.reshape(f_rows, [1, 1, 1, T]), ttnn.TILE_LAYOUT), ttnn.float32)
        return ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(ttnn.add(ftile, self.off_d), ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [T]
        )

    def _finish_draft(self, st, f_rows):
        T = self.T_d
        fidx = ttnn.typecast(ttnn.reshape(f_rows, [T, 1]), ttnn.uint32)
        m = self._rows("mask", fidx, [T, 1, 1, L_D])
        st["mask"] = ttnn.repeat(m, [1, 1, NH, 1])
        return st

    def build_draft(self, f_rows):
        """f_rows: int32 [T_d] row-major, the frontier position (position of the last verified input token) of every draft row's user."""
        T = self.T_d
        q = self._draft_pos(f_rows)
        st, _ = self._gather(q, T)
        return self._finish_draft(st, f_rows)

    def _i32_rows(self, e, T):
        v = ttnn.to_layout(ttnn.slice(e, [0, 0, 0], [T, 1, 1]), ttnn.TILE_LAYOUT)
        return ttnn.reshape(ttnn.to_layout(ttnn.typecast(v, ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [T])

    def build_verify(self, pos_v):
        """pos_v: int32 [T_v] row-major (position of every verify row) -> RoPE rows + the per-j ring slot indices (``paged_update_cache`` RMWs whole
        tiles: rows of one user must write in separate calls, the others skip with -1)."""
        st, idx = self._gather(pos_v, self.T_v)
        return self._finish_verify(st, idx)

    def _finish_verify(self, st, idx):
        T = self.T_v
        slot = self._i32_rows(ttnn.embedding(idx, self.t["ring"], layout=ttnn.ROW_MAJOR_LAYOUT), T)
        f1 = ttnn.add(
            ttnn.typecast(ttnn.to_layout(ttnn.reshape(slot, [1, 1, 1, T]), ttnn.TILE_LAYOUT), ttnn.float32), 1.0
        )
        if os.environ.get("DSV41_DRAFT_RINGJ_VEC", "0") == "1":
            # all n slot-index vectors in one multiply / subtract / typecast / untilize (bit-identical: the same integer-valued fp32 arithmetic), then n row slices
            ii = ttnn.to_layout(
                ttnn.typecast(ttnn.subtract(ttnn.multiply(f1, self.jmask_all), 1.0), ttnn.int32), ttnn.ROW_MAJOR_LAYOUT
            )  # [1,1,n,T]
            st["ring_j"] = [ttnn.reshape(ttnn.slice(ii, [0, 0, j, 0], [1, 1, j + 1, T]), [T]) for j in range(self.n)]
            return st
        st["ring_j"] = [
            ttnn.reshape(
                ttnn.to_layout(
                    ttnn.typecast(ttnn.subtract(ttnn.multiply(f1, self.jmask[j]), 1.0), ttnn.int32),
                    ttnn.ROW_MAJOR_LAYOUT,
                ),
                [T],
            )
            for j in range(self.n)
        ]
        return st
