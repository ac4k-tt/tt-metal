# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import model as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.ccl_lean import make_lean, make_lean_sems
from models.demos.blackhole.deepseek_v41_flash.tt.paged_attention import paged_enabled
from models.demos.gpt_oss.config import mesh_4x8

from .attention import DSV41Attention, DSV41CompressedAttention
from .galaxy_topology import TWO_ROW_TP8_UMD_IDS, two_row_ccl_manager, validate_two_row_mesh
from .layer import DSV41Layer
from .loader import load_layer
from .paged_attention import DSV41PagedAttention, DSV41PagedCompressedAttention


class DSV41DecodeChain(_tt.DSV41DecodeChain):
    def __init__(self, mesh_device, users_per_row=4, max_comp=128, log=print):
        self.md = mesh_device
        self.rows, self.cols = tuple(mesh_device.shape)
        self.T = users_per_row
        self.B = self.rows * users_per_row
        self.max_comp = max_comp
        self.log = log
        self.mesh_config = make_lean(mesh_4x8())
        validate_two_row_mesh(mesh_device)
        # The shared model CCL runs TP collectives. EP dispatch and combine select DP-axis links separately.
        from .ops.collectives import two_row_collectives

        self.ccl = two_row_ccl_manager(mesh_device)
        self.mesh_config = two_row_collectives(self.mesh_config, mesh_device)
        sites = ", ".join(sorted(mesh_device._dsv41_recursive_halving_sites)) or "off"
        log(
            f"DSV4.1 two-row TP8 UMD groups {TWO_ROW_TP8_UMD_IDS}, default TP topology Linear, "
            f"{self.ccl.num_links} forwarding link(s), recursive-halving decode sites: {sites}"
        )
        make_lean_sems(
            self.ccl
        )  # the one-worker CCL semaphores are created here, next to the CCLManager's own (before any layer / moe warmup touches L1)
        self.sources = {}  # kv-source layer id -> its attention module
        self.moe_buffers = None  # persistent MoE scratch buffers, built by the first layer and shared by all later ones
        # ---- paged KV (DSV41_PAGED=1): shared row-major pool + per-user page tables, see tt/paged_ops.py
        self.paged = paged_enabled()
        self.kvpool = None
        self.ring_slots = 0
        self.index_owner = {}  # kv-source layer -> its DSV41DecodeIndexer (key slab owner)
        if self.paged:
            from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import PAGE_TOKENS, PagedKVPool

            self.max_ctx = int(os.environ.get("DSV41_PAGED_CTX", "4096"))
            pages_per_user = -(-self.max_ctx // PAGE_TOKENS)
            self.kvpool = PagedKVPool(
                mesh_device,
                users_per_row,
                num_pages=int(os.environ.get("DSV41_PAGED_PAGES", users_per_row * pages_per_user)),
                n_ring_layers=int(os.environ.get("DSV41_PAGED_RING_LAYERS", "40")),
                max_ctx=self.max_ctx,
                dtype=ttnn.fp8_e4m3 if os.environ.get("DSV41_PAGED_KV", "bf16") == "fp8" else ttnn.bfloat16,
            )
            self.kvpool.stage_begin()
            self.use_indexer = os.environ.get("DSV41_PAGED_INDEXER", "0") == "1"

    def build_layer(self, L, chain, w=None):
        """chain: the saved per-layer dict from ref_chain (state, gate_cutoff). ``w``: preloaded ``load_layer(L)``."""
        import os as _os
        import time as _time

        _prof = _os.environ.get("DSV41_BUILD_PROFILE") == "1"
        t_start = _time.perf_counter()
        w = (
            w
            if w is not None
            else load_layer(
                L, max_seq_len=self.max_ctx + 64 if self.paged else 256, with_indexer=self.paged and self.use_indexer
            )
        )
        meta, state = w["meta"], chain["state"]
        S = chain["S"]
        kw = dict(users_per_row=self.T)
        if self.paged:
            attn = self._build_paged_attention(L, meta, w, state, S)
        elif meta["ratio"] == 0:
            attn = DSV41Attention(self.md, self.mesh_config, self.ccl, w["attn"], w["freqs_cis"], max_seq=256, **kw)
            attn.load_window(state["window"][:, :S])
        elif meta["is_kv_source"]:
            attn = DSV41CompressedAttention(
                self.md,
                self.mesh_config,
                self.ccl,
                w["attn"],
                w["freqs_cis"],
                meta["ratio"],
                w["compressor"],
                max_comp=self.max_comp,
                **kw,
            )
            attn.load_state(
                state["window"], state["comp"], state.get("kv_state"), state.get("score_state"), start_pos=S
            )
            self.sources[L] = attn
        else:
            attn = DSV41CompressedAttention(
                self.md,
                self.mesh_config,
                self.ccl,
                w["attn"],
                w["freqs_cis"],
                meta["ratio"],
                None,
                max_comp=self.max_comp,
                source=self.sources[meta["kv_source"]],
                **kw,
            )
            attn.load_state(state["window"], None, None, None)
        if _prof:
            ttnn.synchronize_device(self.md)
            print(f"BUILDT layer {L}: host load + attention build {_time.perf_counter() - t_start:6.2f} s", flush=True)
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

    def _build_paged_attention(self, L, meta, w, state, S):
        from models.demos.blackhole.deepseek_v41_flash.tt.indexer import default_backend

        from .indexer import DSV41DecodeIndexer

        slot, self.ring_slots = self.ring_slots, self.ring_slots + 1
        pool = self.kvpool
        if not pool.allocs[0].pages:  # first layer: admit every user (prefilled S tokens + the decode lookahead)
            for b in range(self.B):
                pool.admit(b, S + 1, reserve_tokens=int(os.environ.get("DSV41_PAGED_LOOKAHEAD", "128")))
            pool.sync_page_table()
        kw = dict(users_per_row=self.T)
        if meta["ratio"] == 0:
            attn = DSV41PagedAttention(self.md, self.mesh_config, self.ccl, w["attn"], w["freqs_cis"], pool, slot, **kw)
            attn.load_ring(state["window"])
            return attn
        idx = None
        if self.use_indexer and "indexer" in w:
            iw = w["indexer"]
            n_alloc = -(-(self.max_ctx // meta["ratio"] + 32) // 32) * 32
            idx = DSV41DecodeIndexer(
                self.md,
                iw,
                w["freqs_cis"],
                users_per_row=self.T,
                n_alloc=n_alloc,
                ratio=meta["ratio"],
                key_dtype=ttnn.bfloat8_b,
                fp4_q=True,
                backend=default_backend(self.max_ctx // meta["ratio"]),
            )
            if meta["is_kv_source"]:
                idx.set_key_weights(iw["wk"], iw["k_norm"])
                idx.load_keys(state["index_k"] if "index_k" in state else torch.zeros(self.B, 0, 128))
                self.index_owner[L] = idx
            else:
                idx.k_cache = self.index_owner[meta["kv_source"]].k_cache  # layers 24..36 score against layer 20's keys
        if meta["is_kv_source"]:
            attn = DSV41PagedCompressedAttention(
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
                indexer=idx,
                **kw,
            )
            attn.load_state(
                state["window"], state["comp"], state.get("kv_state"), state.get("score_state"), start_pos=S
            )
            self.sources[L] = attn
        else:
            attn = DSV41PagedCompressedAttention(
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
                indexer=idx,
                **kw,
            )
            attn.load_state(state["window"], None, None, None)
        return attn
