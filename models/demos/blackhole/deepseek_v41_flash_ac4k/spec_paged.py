# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_key_chain as _KC
from models.demos.blackhole.deepseek_v41_flash.tt import spec_paged as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import _FP4_FUSED, DIM, _cs_consts
from models.demos.blackhole.deepseek_v41_flash.tt.spec_paged import _FUSED_SCORE, _canonical_ids

from .indexer import DSV41DecodeIndexer
from .decode import DSV41DecodeChain
from .paged_attention import DSV41PagedAttention, DSV41PagedCompressedAttention
from .spec_attention import SpecCompressedAttention
from .spec_attention import _PagedMixin as _SpecFinish


class SpecIndexer(_tt.SpecIndexer, DSV41DecodeIndexer):
    def forward(self, x, qr, st, return_scores=False):
        if _FUSED_SCORE and not return_scores and "nvalid" in st and self.R <= 32:
            # fused score + validity mask (tt/idx_score.py, bit-identical to score() + mask_scores(); DSV41_IDX_FUSED=0 restores the chain)
            from models.demos.blackhole.deepseek_v41_flash.tt.idx_score import score_mask_fused

            q, w = self.project(
                x, qr, st, want_w=os.environ.get("DSV41_OL_QPOST", "0") != "1"
            )  # (the fused score reads self._w_flat)
            if self.cs and not self.head_mode:
                # column-sharded slab: this column scores its local slots (valid local counts per row), local top-k, candidate all_gather, global top-k (tt/indexer_colshard.py)
                from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import _cs_fast, cs_select

                vl = self._cs_vl(st)
                sc = score_mask_fused(
                    q, self.k_cache, self._w_flat, self._cs_nvalid_u32(st), self.n, self.n_score, valid=vl
                )
                sc = self._candidate_scores(sc, st)
                ids = cs_select(
                    self,
                    _cs_consts(self.md, self.n_alloc),
                    ttnn.reshape(sc, [self.R, 1, 1, self.n_score]),
                    self.R,
                    self.n_score,
                    None,
                    vl,
                )[0]
                return ids if _cs_fast() else _canonical_ids(ids)  # (the fast merge returns the ids ascending already)
            slab = self.k_head if self.head_mode else self.k_cache
            sc = score_mask_fused(q, slab, self._w_flat, self._nvalid_u32(st), self.n, self.n_score, valid=st["valid"])
            sc = self._candidate_scores(sc, st)
            from models.demos.blackhole.deepseek_v41_flash.tt import idx_select as _SEL

            if _SEL.enabled():
                # DSV41_IDX_SELASC (NOT bit-exact: ties at the k-th score lowest index first): top-k ids ascending in one program
                return _SEL.sel_asc(sc, self.topk, valid=st["valid"])
            ids = ttnn.experimental.topk_large_indices(sc, k=self.topk, valid_length_tensor=st["valid"])
            ids = ids if ids.shape[0] == self.R else ttnn.reshape(ids, [self.R, 1, 1, self.topk])
            return _canonical_ids(
                ids, int(sc.shape[-1])
            )  # the ascending-order pass of select() when the base has it (DSV41_IDX_SORT), else identity
        return super().forward(x, qr, st, return_scores)

    def append_key_block(self, lat_pre, st):
        """lat_pre [1,1,R,512] bf16 tile: the block's pooled latents BEFORE RoPE; writes the keys of the group-completing rows."""
        U, n, R = self.T, self.n, self.R
        k = None
        if _KC.enabled():  # DSV41_FUSE_KEY_CHAIN=1: the 6 programs below as one (None: not covered, stock chain)
            k = _KC.key_chain(lat_pre, self.wk, self.k_norm_w, st["iCg"], st["iSg"], self.P, self.k_eps)
        if k is None:
            k = ttnn.linear(lat_pre, self.wk, compute_kernel_config=self.ckc)  # [1,1,R,128]
            k = ttnn.rms_norm(ttnn.typecast(k, ttnn.bfloat16), weight=self.k_norm_w, epsilon=self.k_eps)
            k = ttnn.addcmul(
                ttnn.multiply(k, st["iCg"]), ttnn.matmul(k, self.P, compute_kernel_config=self.ckc), st["iSg"]
            )
        if os.environ.get("DSV41_OL_KEYROWS", "0") == "1" and self.cs and getattr(self, "U_slab", None) in (None, U):
            from .ops import ol_idx

            if ol_idx.keyrows_ok(k, U, n, self._kcfg):
                # otherlayers: fp4 + the per-block-index update tiles in ONE program (pad, fp4_fused, slice, to_layout and n x (slice, to_layout, to_memory_config) removed)
                kjs = ol_idx.key_rows(k, U, n, self._kcfg)
                ents, ents_head = self._cs_ent_lists(st)
                from models.demos.blackhole.deepseek_v41_flash.tt import ol_kappend

                # U_slab != U (decode bucket) never gets here (outer condition) and kappend_ok also refuses a slab whose user count != U: stock path below

                if ol_kappend.enabled() and ol_kappend.kappend_ok(
                    kjs, self.k_cache, self.k_head, ents, ents_head, U, n
                ):
                    ol_kappend.key_append(kjs, self.k_cache, self.k_head, ents, ents_head, U, n)
                    for kj in kjs:
                        ttnn.deallocate(kj)
                    return
                for j in range(n):
                    ttnn.experimental.paged_update_cache(
                        self.k_cache, kjs[j], update_idxs_tensor=ents[j], page_table=None
                    )
                    ttnn.experimental.paged_update_cache(
                        self.k_head, kjs[j], update_idxs_tensor=ents_head[j], page_table=None
                    )
                    ttnn.deallocate(kjs[j])
                return
        if _FP4_FUSED and k.dtype == ttnn.bfloat16:
            k = self._fp4_fused_rows(k)
        else:
            k = ttnn.typecast(
                self._fp4_blocks(ttnn.reshape(ttnn.typecast(k, ttnn.float32), (1, 1, R * 4, 32))), ttnn.bfloat16
            )
        k_rm = ttnn.reshape(ttnn.to_layout(ttnn.reshape(k, (1, 1, R, DIM)), ttnn.ROW_MAJOR_LAYOUT), (U, n, DIM))
        if (
            self.cs
        ):  # column-sharded slab: the local slot on the owner column, -1 (skip) elsewhere; head slab: the entries < n_head (both computed once per step and ratio)
            ents, ents_head = self._cs_ent_lists(st)
        else:
            ents = self._ent_per_j(st)
        for j in range(n):
            kj = ttnn.slice(k_rm, [0, j, 0], [U, j + 1, DIM])  # [U,1,128] row-major
            Us = getattr(self, "U_slab", None)
            if Us is not None and Us != U:
                # decode bucket: the update takes one row per slab user: the users outside the bucket get a zero key and the skip index -1
                kj = ttnn.pad(kj, [(0, Us - U), (0, 0), (0, 0)], 0.0)
                ent_j = ttnn.concat([ents[j], self._pad_idx], dim=0)
                Uk = Us
            else:
                ent_j, Uk = ents[j], U
            kj = ttnn.to_layout(ttnn.reshape(kj, (1, Uk, 1, DIM)), ttnn.TILE_LAYOUT)  # one tile per user, key in row 0
            kj = ttnn.to_memory_config(kj, self._kcfg)
            ttnn.experimental.paged_update_cache(self.k_cache, kj, update_idxs_tensor=ent_j, page_table=None)
            if (
                self.cs
            ):  # the replicated head slab holds the entries < n_head too (ent_j is already the LOCAL slot: the head takes the global entry)
                ent_h = ents_head[j] if Us is None or Us == U else ttnn.concat([ents_head[j], self._pad_idx], dim=0)
                ttnn.experimental.paged_update_cache(self.k_head, kj, update_idxs_tensor=ent_h, page_table=None)
            ttnn.deallocate(kj)
        Us = getattr(self, "U_slab", None)
        if Us is not None and Us != U:
            self._slab_view()


class SpecPagedWindowAttention(_tt.SpecPagedWindowAttention, _SpecFinish, DSV41PagedAttention):
    pass


class SpecPagedCompressedAttention(_tt.SpecPagedCompressedAttention, _SpecFinish, DSV41PagedCompressedAttention):
    _compress_block = SpecCompressedAttention._compress_block

    commit = SpecCompressedAttention.commit


class SpecPagedChain(_tt.SpecPagedChain, DSV41DecodeChain):
    def _indexer(self, L, meta, w):
        if not (self.use_indexer and "indexer" in w):
            return None
        iw = w["indexer"]
        r = meta["ratio"]
        idx = SpecIndexer(
            self.md,
            iw,
            w["freqs_cis"],
            users_per_row=self.U,
            n_alloc=-(-(self.ctx // r + 32) // 32) * 32,
            ratio=r,
            key_dtype=ttnn.bfloat8_b,
            fp4_q=True,
            backend="matmul",
            n=self.n,
        )
        if meta["is_kv_source"]:
            idx.set_key_weights(iw["wk"], iw["k_norm"])
            idx.load_keys(torch.zeros(self.n_users, 0, 128))
            self.index_owner[L] = idx
        else:
            idx.k_cache = self.index_owner[meta["kv_source"]].k_cache  # layers 24..36 score against layer 20's keys
        return idx

    def build_layer(self, L, chain, w=None):
        from .layer import DSV41Layer
        from .loader import load_layer

        w = w if w is not None else load_layer(L, max_seq_len=self.ctx + 64, with_indexer=self.use_indexer)
        meta = w["meta"]
        slot, self.ring_slots = self.ring_slots, self.ring_slots + 1
        kw = dict(users_per_row=self.U, n=self.n)
        pool = self.kvpool
        if meta["ratio"] == 0:
            attn = SpecPagedWindowAttention(
                self.md, self.mesh_config, self.ccl, w["attn"], w["freqs_cis"], pool, slot, **kw
            )
        elif meta["is_kv_source"]:
            attn = SpecPagedCompressedAttention(
                self.md,
                self.mesh_config,
                self.ccl,
                w["attn"],
                w["freqs_cis"],
                meta["ratio"],
                w["compressor"],
                pool,
                slot,
                L,
                indexer=self._indexer(L, meta, w),
                **kw,
            )
            attn.init_state(self.n_users)
            self.sources[L] = attn
        else:
            attn = SpecPagedCompressedAttention(
                self.md,
                self.mesh_config,
                self.ccl,
                w["attn"],
                w["freqs_cis"],
                meta["ratio"],
                None,
                pool,
                slot,
                meta["kv_source"],
                source=self.sources[meta["kv_source"]],
                indexer=self._indexer(L, meta, w),
                **kw,
            )
        layer = DSV41Layer(
            self.md,
            self.mesh_config,
            self.ccl,
            attn,
            w["norms"],
            w["mhc"],
            w["moe"],
            gate_bias_shift=chain["gate_cutoff"],
            users_per_row=self.T,
            moe_buffers=self.moe_buffers,
        )
        if self.moe_buffers is None:
            self.moe_buffers = layer.moe.decode.buffers
        return layer, attn
