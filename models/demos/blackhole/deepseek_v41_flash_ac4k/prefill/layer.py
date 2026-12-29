# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.common.moe.tt_moe_decode import TTMoEDecode, _TTMoEDecodeBuffers
from models.demos.blackhole.deepseek_v41_flash.tt import moe_overlap, pf_glue
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_layer as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import clamp_text
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_layer import (
    _G1_BUFFERS,
    CONFIG_PATH,
    PkList,
    _drain,
    _dump_marks,
    _free,
    _mark,
    big_batch_scores_config,
    moe_g_for,
    pack_streams,
    shared_big,
    with_height_shard,
)
from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

from ..moe_block import load_moe_decode_config


class DSV41PrefillMoE(_tt.DSV41PrefillMoE):
    def __init__(self, moe_block, T=32, buffers=None, g=None):
        md = moe_block.mesh_device
        G = (
            moe_g_for(moe_block.decode.config.batch_per_device) if g is None else g
        )  # G consecutive 32-token chunks per moe_compute call
        T = T * G
        text = clamp_text(CONFIG_PATH.read_text(), "prefill")
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {T} ", 1)
        text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
            "  shared_expert_ids_to_devices: fully_replicated\n", ""
        )
        cfg = load_moe_decode_config(text, ttnn.Topology.Linear, md)
        if cfg.mesh_shape != tuple(md.shape):
            cfg = cfg.with_mesh_shape(tuple(md.shape))
        cfg = with_height_shard(cfg, T)
        if T > 96:
            cfg = cfg.model_copy(update={"dispatch_input_expert_scores_memory_config": big_batch_scores_config(T)})
        if cfg.num_fast_reduce_outputs == 1:
            cfg = cfg.model_copy(
                update={"reduce": cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})}
            )
        self.T, self.md, self.gate = T, md, moe_block.gate
        dec = object.__new__(TTMoEDecode)
        dec.config = cfg
        dec.expert_state = moe_block.decode.expert_state  # shared weights
        if buffers is None:
            bd = cfg.buffers.model_dump()
            bd["compute_tilize_drain_core"] = ttnn.experimental.get_moe_tilize_drain_core(
                md,
                cfg.compute.output_height_shard_dim,
                auto_output_width_shard_dim(cfg.hidden_size),
                cfg.hidden_size,
                mux_core_range_set=cfg.compute.mux_core_range_set,
            )
            buffers = _TTMoEDecodeBuffers(md, **bd)
        dec.buffers = buffers
        self.decode = dec
        self.g1 = None
        if (
            G > 1
        ):  # fallback front-end at T = 32 for chunk counts that are not a multiple of G (shares the expert weights, own shared buffers)
            self.g1 = DSV41PrefillMoE(moe_block, T=32, buffers=_G1_BUFFERS.get(id(md)), g=1)
            _G1_BUFFERS.setdefault(id(md), self.g1.decode.buffers)

    def warmup(self):
        """Compile this front-end's moe_compute program (and its T=32 fallback) once with a small free hole under the persistent L1 allocations
        (see ``DSV41MoEBlock.warmup``): the program's persistent 320 B global semaphore is created on its first compile, while the call's ~560-650 KB
        L1 outputs are live, and would otherwise land mid-L1 (~846 KB) and cap the static CB region of every later program (the prefill SDPA at
        head_dim 512 then throws 'Statically allocated circular buffers ... clash with L1 buffers'; seen at U=1). Called once, eagerly, before the
        first prefill compile / trace capture. DSV41_PREFILL_MOE_WARM=0 disables it."""
        if getattr(self, "_warm", False):
            return
        self._warm = True
        if callable(getattr(self.decode.expert_state, "splitk_weights", None)):
            return
        md, T = self.md, self.T
        H = self.decode.config.hidden_size
        nb = ttnn.get_memory_view(md, ttnn.BufferType.L1).num_banks
        row = lambda n: ttnn.empty(
            [1, 1, 32, 32 * nb * n],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        hole, fence = row(1), row(2)
        ttnn.deallocate(hole)
        up = lambda shape, lay: ttnn.from_torch(
            torch.zeros(shape),
            device=md,
            dtype=ttnn.bfloat16,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        out = self.forward(up([1, 1, T, H], ttnn.TILE_LAYOUT), up([T, 1, 1, H], ttnn.ROW_MAJOR_LAYOUT))
        ttnn.synchronize_device(md)
        ttnn.deallocate(out)
        ttnn.deallocate(fence)
        if self.g1 is not None:
            self.g1.warmup()


class DSV41PrefillLayer(_tt.DSV41PrefillLayer):
    def _moe_unified(self, st, n8):
        """Routed experts through the deepseek_prefill pipeline for the whole chunk (tt/prefill_unified_moe.py ``moe_cols``): the own 32-token chunks of
        all n8 groups go through ONE route / all-gather / dispatch / experts / combine / reduce-scatter -> list of the own [1,1,32,D] chunks.
        """
        from .unified_moe import moe_cols

        L, T = self.L, self.T
        hh_own = ttnn.concat([e[4] for e in st], dim=2) if n8 > 1 else st[0][4]
        ov = None
        self._sh_pre = None
        if (
            moe_overlap.enabled()
            and hasattr(L.shared, "w01")
            and (moe_overlap.explicit() or hasattr(L.shared, "wg"))
            and hh_own.shape[2] <= moe_overlap.MAX_M
        ):  # shared expert on a sub-device concurrently with the dispatch (tt/moe_overlap.py)
            ov = moe_overlap.SDOverlap.get(L.mesh_device)
            box = []
            overlap = (ov, lambda: box.append(ov.shared(L.shared, hh_own)))
        else:
            overlap = None
        own = moe_cols(
            self.umoe, L.moe.gate, hh_own, L.mesh_config, L.ccl, overlap=overlap, vl=self.vl_rows, pad=self.pad_rows
        )  # [1,1,n8*32,D]
        if overlap is not None:
            self._sh_pre = (
                box[0],
                hh_own if n8 > 1 else None,
            )  # hh_own is read by async shared-expert kernels: freed with the shared output
        elif n8 > 1:
            ttnn.deallocate(hh_own)
        if (
            n8 == 1
        ):  # U=2 x C=128: a full-extent slice aliases ``own`` (freeing it would free the result: "Tensor is not allocated")
            return [own]
        D = own.shape[3]
        outs = [ttnn.slice(own, [0, 0, g * T, 0], [1, 1, (g + 1) * T, D]) for g in range(n8)]
        ttnn.deallocate(own)
        return outs

    def forward_cols_pk(self, xs, pres, S, s0=0):
        """forward_cols with the mHC pieces on the packed stream layout (one call per sub-block over all of the column's own tokens instead
        of a loop over 32-token chunks of 4->32 padded streams). xs / pres: lists of chunks (first layer, after Engram) or PkLists.
        """
        L, T = self.L, self.T
        converted = not getattr(xs, "packed", False)
        if converted:
            xs, pres = pack_streams(xs, pres)
        x, pre_in = xs[0], pres[0]
        N, D = int(x.shape[2]), int(x.shape[3]) // 4
        n8 = N // T
        assert self.umoe is not None or self.pmoe.T == 8 * T, "column split needs DSV41_MOE_G=8 (or the unified MoE)"
        mc, cc = L.mesh_config, L.ccl
        eps = L.eps
        pka, pkf = self._pk()
        # DSV41_PF_GLUE_TC / _FUSE (T19): pk_comb reads bf16 y operands directly, no bf16 -> fp32 typecast op in front of the expand
        keep16 = pf_glue.on("DSV41_PF_GLUE_TC")
        f32 = lambda t: t if (keep16 or t.dtype == ttnn.float32) else ttnn.typecast(t, ttnn.float32)
        _mark("start")
        pre_a, post_a, comb_a = pka.mixes(x)
        h_own = pka.collapse_norm(x, pre_in, L.attn_norm_w, eps)  # [1,1,N,D] bf16, own chunks g = 0..n8-1
        _mark("mhc_attn")
        hg = mc.allgather(ttnn.reshape(h_own, [n8, 1, T, D]), cc, axis=1, dim=1)  # [n8,8,T,D]: (group, column, token)
        ttnn.deallocate(h_own)
        h = ttnn.reshape(hg, [1, 1, n8 * 8 * T, D])
        pa = self.pa
        pa.rs_tokens = True
        a = pa.forward_dyn(h) if pa.dyn is not None else pa.forward(h, S, s0=s0)  # [1,1,n8*32,D] own chunks
        pa.rs_tokens = False
        _free("h", h)
        _mark("attention")
        a32 = f32(a)
        x2 = pka.expand(a32, x, post_a, comb_a)
        for t in (a32, a, post_a, comb_a) if a32 is not a else (a, post_a, comb_a):
            ttnn.deallocate(t)
        pre_f, post_f, comb_f = pkf.mixes(x2)
        hh = pkf.collapse_norm(x2, pre_a, L.ffn_norm_w, eps)  # [1,1,N,D] bf16
        ttnn.deallocate(pre_a)
        _mark("mhc_expand_collapse")
        if (
            self.umoe is not None
        ):  # unified MoE: all own rows hh [1,1,N,D] in one count-driven pipeline -> own rows [1,1,N,D]
            from .unified_moe import moe_cols

            ov, box, overlap = None, [], None
            if (
                moe_overlap.enabled()
                and hasattr(L.shared, "w01")
                and (moe_overlap.explicit() or hasattr(L.shared, "wg"))
                and hh.shape[2] <= moe_overlap.MAX_M
            ):  # shared expert on a sub-device concurrently with the dispatch (tt/moe_overlap.py), as in _moe_unified
                ov = moe_overlap.SDOverlap.get(L.mesh_device)
                overlap = (ov, lambda: box.append(ov.shared(L.shared, hh)))
            ms = [moe_cols(self.umoe, L.moe.gate, hh, mc, cc, overlap=overlap, vl=self.vl_rows, pad=self.pad_rows)]
            _mark("moe+allgather")
        else:
            assert self.vl_rows is None, "image input (DSV41_VISION=1) needs the unified prefill MoE"
            route_own = os.environ.get("DSV41_PF_ROUTE_OWN", "1") == "1"
            if (
                route_own
            ):  # router on the column's own chunks once, gathered with the hidden states (instead of 8x redundantly per group)
                sc_all, ix_all = self._route_own(hh, n8)
            hha = mc.allgather(ttnn.reshape(hh, [n8, 1, T, D]), cc, axis=1, dim=1)  # [n8,8,T,D]
            ms = []
            for g in range(n8):
                hh_g = ttnn.reshape(ttnn.slice(hha, [g, 0, 0, 0], [g + 1, 8, T, D]), [1, 1, 8 * T, D])
                tok_g = ttnn.reshape(ttnn.to_layout(hh_g, ttnn.ROW_MAJOR_LAYOUT), [8 * T, 1, 1, D])
                if route_own:
                    k_ = sc_all.shape[3]
                    sc_g = ttnn.slice(sc_all, [g * 8 * T, 0, 0, 0], [(g + 1) * 8 * T, 1, 1, k_])
                    ix_g = ttnn.slice(ix_all, [g * 8 * T, 0, 0, 0], [(g + 1) * 8 * T, 1, 1, k_])
                    mg = self.pmoe.forward_routed(tok_g, sc_g, ix_g)
                    ttnn.deallocate(sc_g)
                    ttnn.deallocate(ix_g)
                else:
                    mg = self.pmoe.forward(hh_g, tok_g)  # [1,1,256,D/8]
                ttnn.deallocate(hh_g)
                ttnn.deallocate(tok_g)
                m_own = ttnn.experimental.all_to_all_async_generic(
                    mg, in_dim=3, out_dim=2, num_links=cc.num_links, topology=cc.topology, cluster_axis=1
                )
                ttnn.deallocate(mg)
                ms.append(m_own)
            ttnn.deallocate(hha)
            if route_own:
                ttnn.deallocate(sc_all)
                ttnn.deallocate(ix_all)
            _mark("moe+allgather")
        if (
            self.umoe is not None and overlap is not None
        ):  # shared output computed during the dispatch; hh is read by those async kernels until the expand
            sh_all = box[0]
        else:
            sh_all = shared_big(L.shared, hh)
            ttnn.deallocate(hh)
        _mark("shared")
        m_all = f32(ttnn.concat(ms, dim=2) if len(ms) > 1 else ms[0])
        for t in ms:
            if t is not m_all:
                ttnn.deallocate(t)
        x3 = pkf.expand(m_all, x2, post_f, comb_f, sh_all)
        for t in (m_all, sh_all, x2, post_f, comb_f):
            ttnn.deallocate(t)
        if self.umoe is not None and overlap is not None:
            ttnn.deallocate(hh)
        if converted:  # the caller owns (and frees) the chunk lists it passed in, we own the packed copies we made
            ttnn.deallocate(x)
            ttnn.deallocate(pre_in)
        _mark("expand_out")
        _dump_marks()
        return PkList([x3]), PkList([pre_f])

    def forward_cols(self, xs, pres, S, s0=0):
        """Column-split layer: xs / pres hold only the 32-token chunks THIS column owns (chunk i of the row belongs to column i % 8, so list
        element g = chunk 8g + column); the 8 columns no longer repeat the token-wise work (mHC, router input, shared expert, expand).
        Per group g of 8 chunks (256 consecutive tokens): all_gather of the attention input / MoE input over the columns, reduce_scatter
        of the attention output over tokens, all_to_all of the MoE output (hidden shard -> own tokens). Needs DSV41_MOE_G=8.
        """
        L, T = self.L, self.T
        n8 = len(xs)
        assert self.umoe is not None or self.pmoe.T == 8 * T, "column split needs DSV41_MOE_G=8 (or the unified MoE)"
        mc, cc = L.mesh_config, L.ccl
        eps = L.eps
        _mark("start")
        mix, hg = [], []
        for i_, (x, p) in enumerate(zip(xs, pres)):
            _drain(L, i_)
            mix.append(L.mhc_attn.mixes(x))
            h_own = L.mhc_attn.collapse_norm(x, p, L.attn_norm_w, eps)
            hg.append(mc.allgather(h_own, cc, axis=1, dim=2))  # [1,1,256,D] consecutive tokens of group g
            _free("hs", h_own)
        _mark("mhc_attn")
        h = ttnn.concat(hg, dim=2) if n8 > 1 else hg[0]
        if n8 > 1:  # (n8 == 1: h IS hg[0])
            for t in hg:
                ttnn.deallocate(t)
        pa = self.pa
        pa.rs_tokens = True
        a = pa.forward_dyn(h) if pa.dyn is not None else pa.forward(h, S, s0=s0)  # [1,1,n8*32,D] own chunks
        pa.rs_tokens = False
        _free("h", h)
        _mark("attention")
        st = []
        for g in range(n8):
            _drain(L, g)
            a_c = ttnn.slice(a, [0, 0, g * T, 0], [1, 1, (g + 1) * T, a.shape[3]])
            x2 = L.mhc_attn.expand(a_c, xs[g], mix[g][1], mix[g][2])
            _free("a_c", a_c)
            f_pre, f_post, f_comb = L.mhc_ffn.mixes(x2)
            hh = L.mhc_ffn.collapse_norm(x2, mix[g][0], L.ffn_norm_w, eps)
            st.append((x2, f_pre, f_post, f_comb, hh))
        _free("a", a)
        _mark("mhc_expand_collapse")
        ms = []
        if (
            self.umoe is not None
        ):  # DSV41_PREFILL_MOE=unified: the routed experts of the whole chunk in one count-driven pipeline
            ms = self._moe_unified(st, n8)
        assert (
            self.umoe is not None or self.vl_rows is None
        ), "image input (DSV41_VISION=1) needs the unified prefill MoE"
        for g in range(n8 if self.umoe is None else 0):
            _drain(L, g, 2)
            hh_g = mc.allgather(st[g][4], cc, axis=1, dim=2)  # [1,1,256,D]
            tok_g = ttnn.reshape(ttnn.to_layout(hh_g, ttnn.ROW_MAJOR_LAYOUT), [8 * T, 1, 1, hh_g.shape[3]])
            mg = self.pmoe.forward(hh_g, tok_g)  # [1,1,256,D/8]
            ttnn.deallocate(hh_g)
            ttnn.deallocate(tok_g)
            m_own = ttnn.experimental.all_to_all_async_generic(
                mg, in_dim=3, out_dim=2, num_links=cc.num_links, topology=cc.topology, cluster_axis=1
            )
            ttnn.deallocate(mg)
            ms.append(m_own)
        _mark("moe+allgather")
        if getattr(self, "_sh_pre", None) is not None:  # computed on the shared-expert sub-device during the dispatch
            sh_all, hh_all = self._sh_pre[0], self._sh_pre[1]
            self._sh_pre = None
            if hh_all is None:
                hh_all = st[0][4]
        else:
            hh_all = ttnn.concat([e[4] for e in st], dim=2) if n8 > 1 else st[0][4]
            sh_all = shared_big(L.shared, hh_all)
        _mark("shared")
        outs, pres_out = [], []
        for g in range(n8):
            _drain(L, g)
            x2, f_pre, f_post, f_comb, hh = st[g]
            sh = ttnn.slice(sh_all, [0, 0, g * T, 0], [1, 1, (g + 1) * T, sh_all.shape[3]])
            x3 = L.mhc_ffn.expand(ms[g], x2, f_post, f_comb, sh)
            outs.append(ttnn.to_memory_config(x3, ttnn.DRAM_MEMORY_CONFIG))
            pres_out.append(ttnn.to_memory_config(f_pre, ttnn.DRAM_MEMORY_CONFIG))
            for tag, t in (("x2", x2), ("hh", hh), ("m", ms[g]), ("sh", sh)):
                _free(tag, t)
        ttnn.deallocate(sh_all)
        if n8 > 1:
            ttnn.deallocate(hh_all)
        _mark("expand_out")
        _dump_marks()
        return outs, pres_out
