# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_attn as FA
from models.demos.blackhole.deepseek_v41_flash.tt import pf_tune
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_paged as PG
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_single as PS
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_sparse as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM, LOCAL_HEADS, WINDOW
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import DIM as IDIM
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import HEADS as IHEADS
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import TOPK
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_attention import gate_user_state
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_sparse import (
    _DUMPN,
    _PERSIST,
    _SORT_OK,
    FIFO_CHUNK,
    GATE_ROWS,
    PAD_HEADS,
    SKIP,
    PrefillKV,
    _col_sharded,
    _itabs,
    _pdbg,
    _qpad_buf,
    _rep,
    ceil32,
    compact_rows,
    lazy_tables_on,
    retile_on,
    zeros_rm,
)

from ..indexer import DSV41DecodeIndexer
from ..ops.fp4 import fp4_fast


class DSV41PrefillIndexer(_tt.DSV41PrefillIndexer):
    def __init__(
        self,
        md,
        users,
        ratio,
        lmax,
        dec=None,
        w_idx=None,
        freqs_cis=None,
        key_owner=None,
        fp4_q=True,
        fp4_k=True,
        alloc_keys=True,
    ):
        self.md, self.U, self.ratio = md, users, ratio
        if dec is None:
            dec = DSV41DecodeIndexer(
                md, w_idx, freqs_cis, users_per_row=users, n_alloc=32, ratio=ratio, backend="matmul", fp4_q=fp4_q
            )
            if "wk" in w_idx:
                dec.set_key_weights(w_idx["wk"], w_idx["k_norm"])
        self.dec = dec
        self.fp4_q, self.fp4_k = fp4_q, fp4_k
        self.key_owner = key_owner
        self.candidate_masks = {}
        self.KL = ceil32(lmax)
        self.keys = None
        if key_owner is None and alloc_keys:
            self.keys = ttnn.zeros([users, 1, self.KL, IDIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md)
        self.cfg = ttnn.IndexerScoreProgramConfig(
            q_chunk_size=int(os.environ.get("DSV41_PIDX_QC", "32")),
            k_chunk_size=int(os.environ.get("DSV41_PIDX_KC", "128")),
            head_group_size=int(os.environ.get("DSV41_PIDX_HG", "0")),
        )
        self.ckc = pf_tune.idx_ckc(dec)
        self.ckc_rope = dec.ckc  # the pair-swap matmul of the RoPE stays exact

    def _fp4(self, x):
        """fp4 (e2m1 / per-32 e8m0) quantise-dequantise of a bf16 tile tensor [..., 128]."""
        if pf_tune.FP4 == "fused" and x.shape[-2] % 32 == 0 and x.dtype == ttnn.bfloat16:
            from ..ops import pf_fp4

            return pf_fp4.fp4_fused(x)  # one generic_op, bit-identical to fp4_fast
        if pf_tune.FP4 in ("fast", "fused"):
            return fp4_fast(x)
        shp = list(x.shape)
        n = 1
        for s in shp[:-1]:
            n *= s
        f = ttnn.reshape(ttnn.typecast(x, ttnn.float32), (1, 1, n * (IDIM // 32), 32))
        y = DSV41DecodeIndexer._fp4_blocks(f)
        return ttnn.typecast(ttnn.reshape(y, shp), ttnn.bfloat16)

    def _candidate_scores(self, scores, user, newest0, *, shard=None, valid=None, width=None, ctx=None):
        """Apply the L20 hierarchy to causal scores. newest0 is the first query's newest physical key slot."""
        config = self.dec.candidates
        cols = shard["cols"] if shard else 1
        score_width = int(scores.shape[-1])
        width = score_width if width is None else width
        if not config or width * cols <= config[1] * config[2]:
            return scores
        from models.demos.blackhole.deepseek_v41_flash.tt.replay_cfg import split_enabled

        from ..ops.index_candidates import candidate_scores

        rows = int(scores.shape[-2])
        # L20 and its four consumers have one index entry per token. Each query pins its own block.
        positions = ttnn.operations.moreh.arange(
            newest0, newest0 + rows, 1, self.md, untilize_out=True, dtype=ttnn.float32
        )
        newest = ttnn.to_layout(ttnn.reshape(positions, [1, 1, rows, 1]), ttnn.TILE_LAYOUT)
        if width < score_width:
            # The eager score op allocates the full key slab and writes only the prefix passed as kv_len.
            scores = ttnn.slice(scores, [0, 0, 0, 0], [1, 1, rows, width])
        if valid is not None:
            valid = ttnn.typecast(ttnn.to_layout(valid, ttnn.TILE_LAYOUT), ttnn.float32)
        source = self if self.key_owner is None else self.key_owner
        split = ctx is not None and split_enabled()
        masks = ctx.__dict__.setdefault("prefill_candidate_masks", {}) if split else source.candidate_masks
        produced = {} if split and config[0] else masks
        selected = candidate_scores(
            ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT),
            config,
            produced,
            user,
            newest,
            cols=cols,
            mc=shard["mc"] if shard else None,
            ccl=shard["ccl"] if shard else None,
            valid=valid,
        )
        if produced is not masks:
            # Trace A computes L20 and trace B reads it. The buffers must retain their addresses
            # across both captures and replays, including while another DynCtx is active.
            if user not in masks:
                masks[user] = [ttnn.empty_like(part) for part in produced[user]]
            for part, destination in zip(produced[user], masks[user], strict=True):
                ttnn.copy(part, destination)
        return ttnn.to_layout(selected, scores.layout)

    def _part(self, pa, q, w, n, rope_start, rope_step, L_end, kind):
        """q RM [1,1,U*n,4096], w RM [1,1,U*n,32]: n query rows per user -> ids [U,1,n,512].
        ``indexer_score_dsa`` derives each device's causal offset from its mesh coordinate (chunk_start + linear device index * Sq): on a replicated mesh only device 0
        would see the requested causality. So the op is told chunk_start = L_end - 32 (every earlier entry visible on every device, no per-device dependence for the
        history) and the causality inside the current chunk's entries (the last n columns) is applied here with a constant staircase mask.
        """
        U = self.U
        tab = _itabs(pa, rope_start, n, rope_step)
        qh = ttnn.permute(ttnn.reshape(q, [U, n, IHEADS, IDIM]), (0, 2, 1, 3))  # [U,32,n,128] RM
        qh = ttnn.to_layout(qh, ttnn.TILE_LAYOUT)
        qh = self._rope(qh, tab)
        if self.fp4_q:
            qh = self._fp4(qh)
        wt = ttnn.to_layout(ttnn.reshape(w, [U, 1, n, IHEADS]), ttnn.TILE_LAYOUT)
        j0 = L_end - n
        stair = self._stair(n, kind)
        per_user = []
        for u in range(U):
            qu = ttnn.slice(qh, [u, 0, 0, 0], [u + 1, IHEADS, n, IDIM])
            wu = ttnn.slice(wt, [u, 0, 0, 0], [u + 1, 1, n, IHEADS])
            sc = ttnn.experimental.indexer_score_dsa(
                qu, self.slab, wu, chunk_start_idx=L_end - 32, kv_len=L_end, program_config=self.cfg, cache_batch_idx=u
            )
            blk = ttnn.to_layout(
                ttnn.add(ttnn.to_layout(ttnn.slice(sc, [0, 0, 0, j0], [1, 1, n, L_end]), ttnn.TILE_LAYOUT), stair),
                ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.experimental.slice_write(blk, sc, [0, 0, 0, j0], [1, 1, n, L_end], [1, 1, 1, 1])
            ttnn.deallocate(blk)
            sc = self._candidate_scores(sc, u, j0, width=L_end)
            ids = ttnn.experimental.topk_large_indices(sc, k=TOPK, valid_length=L_end)  # [1,1,n,512]
            ttnn.deallocate(sc)
            per_user.append(ids)
            ttnn.deallocate(qu)
            ttnn.deallocate(wu)
        out = per_user[0] if U == 1 else ttnn.concat(per_user, dim=0)
        ttnn.deallocate(qh)
        ttnn.deallocate(wt)
        return out

    def select_dyn_sharded(self, h, qr, tab, vis, C, L, ctx=None):
        """Same result as ``select_dyn`` (FIFO slots of the top-512 entries, 0xFFFFFFFF where fewer are visible) from the sharded slab; vis [1,1,C,L/cols + 32] (columns = this
        column's slots + 32 pad slots)."""
        d, U, sh = self.dec, self.U, self.sh
        cols, Lc, mc, ccl = sh["cols"], sh["Lc"], sh["mc"], sh["ccl"]
        w = ttnn.to_layout(ttnn.linear(h, d.wproj, compute_kernel_config=self.ckc), ttnn.ROW_MAJOR_LAYOUT)
        q = ttnn.to_layout(ttnn.linear(qr, d.wq_b, compute_kernel_config=self.ckc), ttnn.ROW_MAJOR_LAYOUT)
        qh = ttnn.to_layout(ttnn.permute(ttnn.reshape(q, [U, C, IHEADS, IDIM]), (0, 2, 1, 3)), ttnn.TILE_LAYOUT)
        c = ttnn.slice(tab[0], [0, 0, 0, HEAD_DIM - IDIM], [int(tab[0].shape[0]), 1, C, HEAD_DIM])
        s_ = ttnn.slice(tab[1], [0, 0, 0, HEAD_DIM - IDIM], [int(tab[0].shape[0]), 1, C, HEAD_DIM])
        qh = self._rope(qh, (c, s_))
        if self.fp4_q:
            qh = self._fp4(qh)
        wt = ttnn.to_layout(ttnn.reshape(w, [U, 1, C, IHEADS]), ttnn.TILE_LAYOUT)
        per_user = []
        for u in range(U):
            qu = ttnn.slice(qh, [u, 0, 0, 0], [u + 1, IHEADS, C, IDIM])
            wu = ttnn.slice(wt, [u, 0, 0, 0], [u + 1, 1, C, IHEADS])
            sc = ttnn.experimental.indexer_score_dsa(
                qu, self.slab, wu, chunk_start_idx=Lc, kv_len=Lc + 32, program_config=self.cfg, cache_batch_idx=u
            )
            sct = ttnn.to_layout(sc, ttnn.TILE_LAYOUT)
            if (
                sct is not sc
            ):  # (the score tensors are 16.8 MiB/bank blocks at a 1M context: never keep more of them alive than the op needs)
                ttnn.deallocate(sc)
            scm = ttnn.where(vis, sct, float("-inf"))
            ttnn.deallocate(sct)
            _pdbg(self.md, "scm")
            scm = self._candidate_scores(scm, u, Lc * cols - C, shard=sh, ctx=ctx)
            ids = ttnn.experimental.topk_large_indices(
                ttnn.to_layout(scm, ttnn.ROW_MAJOR_LAYOUT), k=TOPK, valid_length=Lc + 32
            )
            idf = ttnn.to_layout(
                ttnn.typecast(ids, ttnn.float32), ttnn.TILE_LAYOUT
            )  # local slots, 0xFFFFFFFF -> ~4.3e9
            valid = ttnn.lt(idf, float(Lc))
            _pdbg(self.md, "valid")
            idc = ttnn.typecast(ttnn.where(valid, idf, 0.0), ttnn.uint32)
            _pdbg(self.md, "idc")
            vals = ttnn.where(ttnn.typecast(valid, ttnn.bfloat16), ttnn.gather(scm, 3, index=idc), float("-inf"))
            _pdbg(self.md, "vals")
            pg = ttnn.typecast(
                ttnn.add(ttnn.multiply(idf, float(cols)), sh["cid"]), ttnn.uint32
            )  # FIFO slot = local * cols + column - dL (cid holds column - dL)
            cv = mc.allgather(ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT), ccl, axis=1, dim=3)  # [1,1,C,cols*512]
            cp = mc.allgather(ttnn.to_layout(pg, ttnn.ROW_MAJOR_LAYOUT), ccl, axis=1, dim=3)
            _pdbg(self.md, "cp")
            pos = ttnn.experimental.topk_large_indices(ttnn.to_layout(cv, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
            _pdbg(self.md, "pos")
            posf = ttnn.to_layout(ttnn.typecast(pos, ttnn.float32), ttnn.TILE_LAYOUT)
            _pdbg(self.md, "posf")
            posu = ttnn.typecast(
                ttnn.clamp(posf, max=float(cols * TOPK)), ttnn.uint32
            )  # a sentinel position selects the 0xFFFFFFFF column
            cpe = ttnn.concat([ttnn.to_layout(cp, ttnn.TILE_LAYOUT), sh["skip"]], dim=3)
            _pdbg(self.md, "cpe")
            fin = ttnn.to_layout(ttnn.gather(cpe, 3, index=posu), ttnn.ROW_MAJOR_LAYOUT)
            _pdbg(self.md, "fin")
            per_user.append(fin)
            for t_ in (scm, ids, idf, valid, idc, vals, pg, cv, cp, pos, posf, posu, cpe, qu, wu):
                ttnn.deallocate(t_)
        ttnn.deallocate(qh)
        return per_user[0] if U == 1 else ttnn.concat(per_user, dim=0)

    def alloc_single(self, ctx, L, cols, mc, ccl, owner):
        r, U, md = self.ratio, self.U, self.md
        C = ctx.C
        Cc = C // r
        Cc8 = Cc // cols
        Tl = (Cc + L) // cols
        assert (Cc + L) % cols == 0 and Tl % 32 == 0 and Cc8 % 32 == 0, (r, L, C, cols, Tl, Cc8)
        reg = ctx.__dict__.setdefault("pidx_single", {})
        if r not in reg:
            j = torch.arange(Cc8)
            kidx = torch.stack(
                [(torch.arange(U).view(-1, 1) * Cc + c + cols * j.view(1, -1)).reshape(-1, 1) for c in range(cols)]
            )  # [cols, U*Cc8, 1]: rows of the [U*Cc, 128] key block that column c keeps (global slot of row jj is jj: column jj % cols)
            m = torch.arange(C).view(-1, 1)
            q = torch.arange(Cc8).view(1, -1)
            # query row m sees the scratch entry of slot s = q * cols + c (entry cs + s) iff cs + s < (s0 + m + 1) // r  <=>  s < (m + 1) // r  (s0 % r == 0)
            stair = torch.stack([torch.where((q * cols + c) < ((m + 1) // r), 0.0, float("-inf")) for c in range(cols)])
            reg[r] = {
                "kidx": _col_sharded(
                    md, kidx.reshape(cols * U * Cc8, 1).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
                ),
                "cid": _col_sharded(
                    md, torch.arange(cols, dtype=torch.float32).reshape(cols, 1, 1, 1), ttnn.float32, ttnn.TILE_LAYOUT
                ),
                "stair": _col_sharded(
                    md, stair.reshape(cols, 1, C, Cc8).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT
                ),
                "skip_rm": ttnn.from_torch(
                    torch.full((1, 1, C, 32), SKIP, dtype=torch.int64).to(torch.int32),
                    device=md,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                ),
            }
        self.sh = dict(reg[r], cols=cols, Lc=Tl, mc=mc, ccl=ccl, single=True, Cc=Cc, Cc8=Cc8)
        self.KL_full = Cc + L
        self.KL = Tl
        from models.demos.blackhole.deepseek_v41_flash.tt.prefill_dyn import memitem

        with memitem(md, "single_ctx(nvalid,kofs)"):
            ctx.sg.ensure(r)
        if owner:
            self.keys_rm = None
            shared = None if getattr(ctx, "share", None) is None else ctx.share["keys"].get(id(self))
            with memitem(md, "index_key_FIFO(per slot)"):
                if (
                    shared is not None
                ):  # slot-bucket context (DSV41_PREFILL_SLOT_BUCKETS): slots 0..U-1 of the main context's FIFO, same buffer
                    from .model import DSV41PrefillModel

                    assert int(shared.shape[2]) == Tl + 32, (tuple(shared.shape), Tl)
                    self.keys = DSV41PrefillModel.slot_prefix_view(shared, U)
                    self._keys_view = True
                else:
                    self.keys = ttnn.zeros(
                        [U, 1, Tl + 32, IDIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md
                    )

    def select_single(self, h, qr, tab, C, ctx):
        """ids [U,1,C,512] = GLOBAL slots (scratch / history layout) of the top-512 entries of every query of the chunk (0xFFFFFFFF where fewer are visible): per column the local top-512 of the
        valid prefix of its slab, merged over the 8 columns."""
        d, U, sh = self.dec, self.U, self.sh
        r = self.ratio
        cols, Lc, mc, ccl, Cc8 = sh["cols"], sh["Lc"], sh["mc"], sh["ccl"], sh["Cc8"]
        nvalids = ctx.sg.nvalid[
            r
        ]  # one [1,1,1,1] length per slot (DSV41_PREFILL_UP_BATCH: every slot its own chunk start; else one shared)
        tk = PS.Ticker(self.md, f"select_single r{r}")
        w = ttnn.to_layout(ttnn.linear(h, d.wproj, compute_kernel_config=self.ckc), ttnn.ROW_MAJOR_LAYOUT)
        _qb_pc = (
            ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(12, 10),
                in0_block_w=8,
                out_subblock_h=2,
                out_subblock_w=1,
                out_block_h=2,
                out_block_w=11,
                per_core_M=2,
                per_core_N=11,
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=True,
            )
            if (int(qr.shape[-2]) == 512 and int(qr.shape[-1]) == 1280 and int(d.wq_b.shape[-1]) == 4096)
            else None
        )
        if FA.on("DSV41_FA_IDXQ"):  # head split + addcmul RoPE in one program (tt/fuse_attn.py idx_q)
            q = ttnn.linear(qr, d.wq_b, compute_kernel_config=self.ckc, program_config=_qb_pc)
            qh = FA.idx_q(q, tab, pf_tune.p64(self.md), U, C)
            ttnn.deallocate(q)
        else:
            q = ttnn.to_layout(
                ttnn.linear(qr, d.wq_b, compute_kernel_config=self.ckc, program_config=_qb_pc), ttnn.ROW_MAJOR_LAYOUT
            )
            qh = ttnn.to_layout(ttnn.permute(ttnn.reshape(q, [U, C, IHEADS, IDIM]), (0, 2, 1, 3)), ttnn.TILE_LAYOUT)
            c = ttnn.slice(tab[0], [0, 0, 0, HEAD_DIM - IDIM], [int(tab[0].shape[0]), 1, C, HEAD_DIM])
            s_ = ttnn.slice(tab[1], [0, 0, 0, HEAD_DIM - IDIM], [int(tab[0].shape[0]), 1, C, HEAD_DIM])
            qh = self._rope(qh, (c, s_))
        if self.fp4_q:
            qh = self._fp4(qh)
        wt = ttnn.to_layout(ttnn.reshape(w, [U, 1, C, IHEADS]), ttnn.TILE_LAYOUT)
        tk.tick("proj_rope_fp4")
        per_user = []
        for u in range(U):
            nvalid = nvalids[min(u, len(nvalids) - 1)]
            qu = ttnn.slice(qh, [u, 0, 0, 0], [u + 1, IHEADS, C, IDIM])
            wu = ttnn.slice(wt, [u, 0, 0, 0], [u + 1, 1, C, IHEADS])
            kvarg = {"kv_len_tensor": nvalid} if PS.use_kv_tensor() else {"kv_len": Lc + 32}
            sc = ttnn.experimental.indexer_score_dsa(
                qu, self.slab, wu, chunk_start_idx=Lc, program_config=self.cfg, cache_batch_idx=u, **kvarg
            )  # [1,1,C,Lc+32] RM: only the columns [0, nvalid) are written
            if (
                os.environ.get("DSV41_PF_SCORE_MASK") == "1"
            ):  # diagnostics: the columns [nvalid, Lc + 32) of the score buffer are never written: -inf instead of whatever the buffer held
                key_ = ("iota", id(self.md), Lc + 32)
                if key_ not in _PERSIST:
                    _PERSIST[key_] = _rep(
                        self.md,
                        torch.arange(Lc + 32, dtype=torch.float32).reshape(1, 1, 1, -1),
                        ttnn.float32,
                        ttnn.TILE_LAYOUT,
                    )
                nvf = ttnn.typecast(ttnn.to_layout(ttnn.reshape(nvalid, [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32)
                vm = ttnn.typecast(ttnn.repeat(ttnn.lt(_PERSIST[key_], nvf), [1, 1, C, 1]), ttnn.bfloat16)
                sc_t = ttnn.where(vm, ttnn.to_layout(sc, ttnn.TILE_LAYOUT), float("-inf"))
                ttnn.deallocate(sc)
                sc = ttnn.to_layout(sc_t, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(sc_t)
            tk.tick("score")
            scr = ttnn.to_layout(ttnn.slice(sc, [0, 0, 0, 0], [1, 1, C, Cc8]), ttnn.TILE_LAYOUT)
            blk = ttnn.to_layout(ttnn.add(scr, sh["stair"]), ttnn.ROW_MAJOR_LAYOUT)
            ttnn.experimental.slice_write(blk, sc, [0, 0, 0, 0], [1, 1, C, Cc8], [1, 1, 1, 1])
            tk.tick("stair")
            # Scratch slots start at zero. History follows scratch, even when the request resumes from APC.
            sc = self._candidate_scores(sc, u, 0, shard=sh, valid=nvalid, ctx=ctx)
            ids = ttnn.experimental.topk_large_indices(sc, k=TOPK, valid_length_tensor=nvalid)
            tk.tick("topk_local")
            if FA.on(
                "DSV41_FA_IDXP"
            ):  # local top-512 post-processing and merge post-processing in one program each (tt/fuse_attn.py idx_local / idx_final)
                vals, pg = FA.idx_local(sc, ids, sh["cid"], Lc, cols, C)
                idf = valid = idc = posf = posu = cpe = None
                tk.tick("gather_vals")
                cv = mc.allgather(vals, ccl, axis=1, dim=3)  # [1,1,C,cols*512]
                cp = mc.allgather(pg, ccl, axis=1, dim=3)
                tk.tick("allgathers")
                pos = ttnn.experimental.topk_large_indices(ttnn.to_layout(cv, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
                tk.tick("topk_merge")
                fin = FA.idx_final(pos, cp, C)
                tk.tick("final_gather")
            else:
                idf = ttnn.to_layout(
                    ttnn.typecast(ids, ttnn.float32), ttnn.TILE_LAYOUT
                )  # local slots, 0xFFFFFFFF -> ~4.3e9
                valid = ttnn.lt(idf, float(Lc))
                idc = ttnn.typecast(ttnn.where(valid, idf, 0.0), ttnn.uint32)
                vals = ttnn.where(
                    ttnn.typecast(valid, ttnn.bfloat16),
                    ttnn.to_layout(
                        ttnn.gather(sc, 3, index=ttnn.to_layout(idc, ttnn.ROW_MAJOR_LAYOUT)), ttnn.TILE_LAYOUT
                    ),
                    float("-inf"),
                )
                pg = ttnn.typecast(
                    ttnn.add(ttnn.multiply(idf, float(cols)), sh["cid"]), ttnn.uint32
                )  # global slot = local * cols + column
                tk.tick("gather_vals")
                if os.environ.get("DSV41_IDX_AG_TILE", "0") == "1":
                    # gather in TILE layout (3x faster per byte than 1 KB row-major pages: 81 vs 233 us bf16, 125 vs 252 us uint32 at [512,512]) and untilize the gathered result
                    cv = ttnn.to_layout(mc.allgather(vals, ccl, axis=1, dim=3), ttnn.ROW_MAJOR_LAYOUT)
                    cp = ttnn.to_layout(mc.allgather(pg, ccl, axis=1, dim=3), ttnn.ROW_MAJOR_LAYOUT)
                else:
                    cv = mc.allgather(
                        ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT), ccl, axis=1, dim=3
                    )  # [1,1,C,cols*512]
                    cp = mc.allgather(ttnn.to_layout(pg, ttnn.ROW_MAJOR_LAYOUT), ccl, axis=1, dim=3)
                tk.tick("allgathers")
                pos = ttnn.experimental.topk_large_indices(ttnn.to_layout(cv, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
                tk.tick("topk_merge")
                posf = ttnn.to_layout(ttnn.typecast(pos, ttnn.float32), ttnn.TILE_LAYOUT)
                posu = ttnn.typecast(
                    ttnn.clamp(posf, max=float(cols * TOPK)), ttnn.uint32
                )  # a sentinel position selects the 0xFFFFFFFF column
                cpe = ttnn.concat(
                    [cp, sh["skip_rm"]], dim=3
                )  # row-major end to end (the tile conversions of the [C, 4128] candidates cost ~4 ms)
                fin = ttnn.gather(cpe, 3, index=ttnn.to_layout(posu, ttnn.ROW_MAJOR_LAYOUT))
                tk.tick("final_gather")
            per_user.append(fin)
            for t_ in (sc, scr, blk, ids, idf, valid, idc, vals, pg, cv, cp, pos, posf, posu, cpe, qu, wu):
                if t_ is None:
                    continue
                ttnn.deallocate(t_)
        ttnn.deallocate(qh)
        tk.report()
        return per_user[0] if U == 1 else ttnn.concat(per_user, dim=0)

    def select_dyn(self, h, qr, tab, vis, C, L, ctx=None):
        """ids [U,1,C,512] = FIFO slots of the top-512 entries of every query of the chunk (0xFFFFFFFF where fewer are visible)."""
        d, U = self.dec, self.U
        w = ttnn.to_layout(ttnn.linear(h, d.wproj, compute_kernel_config=self.ckc), ttnn.ROW_MAJOR_LAYOUT)
        q = ttnn.to_layout(ttnn.linear(qr, d.wq_b, compute_kernel_config=self.ckc), ttnn.ROW_MAJOR_LAYOUT)
        qh = ttnn.to_layout(ttnn.permute(ttnn.reshape(q, [U, C, IHEADS, IDIM]), (0, 2, 1, 3)), ttnn.TILE_LAYOUT)
        c = ttnn.slice(tab[0], [0, 0, 0, HEAD_DIM - IDIM], [int(tab[0].shape[0]), 1, C, HEAD_DIM])
        s_ = ttnn.slice(tab[1], [0, 0, 0, HEAD_DIM - IDIM], [int(tab[0].shape[0]), 1, C, HEAD_DIM])
        qh = self._rope(qh, (c, s_))
        if self.fp4_q:
            qh = self._fp4(qh)
        wt = ttnn.to_layout(ttnn.reshape(w, [U, 1, C, IHEADS]), ttnn.TILE_LAYOUT)
        per_user = []
        for u in range(U):
            qu = ttnn.slice(qh, [u, 0, 0, 0], [u + 1, IHEADS, C, IDIM])
            wu = ttnn.slice(wt, [u, 0, 0, 0], [u + 1, 1, C, IHEADS])
            sc = ttnn.experimental.indexer_score_dsa(
                qu, self.slab, wu, chunk_start_idx=L - 32, kv_len=L, program_config=self.cfg, cache_batch_idx=u
            )
            scm = ttnn.where(vis, ttnn.to_layout(sc, ttnn.TILE_LAYOUT), float("-inf"))
            scm = ttnn.to_layout(scm, ttnn.ROW_MAJOR_LAYOUT)
            scm = self._candidate_scores(scm, u, L - C, ctx=ctx)
            per_user.append(ttnn.experimental.topk_large_indices(scm, k=TOPK, valid_length=L))
            for t in (sc, scm, qu, wu):
                ttnn.deallocate(t)
        ttnn.deallocate(qh)
        return per_user[0] if U == 1 else ttnn.concat(per_user, dim=0)


class DSV41PrefillSparse(_tt.DSV41PrefillSparse):
    def attend_dyn(self, qh, kv, halo, lat, lat_pre, h, qr, qbufs=None, raw=False):
        """qbufs: U persistent padded row-major [1,32,C,512] q buffers (DSV41_FA_QPRE, qh is None); raw: return the U row-major sparse_sdpa outputs [1,32,C,512] (DSV41_FA_POST)."""
        pa, ctx, U = self.pa, self.ctx, self.U
        r, L, C = pa.ratio, ctx.L[pa.ratio], ctx.C
        Cc = C // r
        kt = self.kvt.t
        paged = PG.read_on()
        if (
            lat is not None and PG.write_on()
        ):  # PF1: the chunk's latents go to the pool pages BEFORE the indexer / attention
            pa.lat_sink(lat)
        if lat is not None and not paged:  # latent FIFO (kv table rows [0, L))
            if (
                L == Cc
            ):  # single-chunk prompt (S_pad == C): the FIFO is just this chunk (a zero-length slice breaks the concat)
                new = self.kvt.rm(lat)
                if getattr(ctx, "umask", None) is not None:
                    gated = gate_user_state(ctx, new, ttnn.slice(kt, [0, 0, 0, 0], [U, 1, L, HEAD_DIM]))
                    ttnn.deallocate(new)
                    new = gated
                ttnn.experimental.slice_write(new, kt, [0, 0, 0, 0], [U, 1, L, HEAD_DIM], [1, 1, 1, 1])
            elif FIFO_CHUNK:
                # in-place shift in row pieces (ascending: a piece reads rows ahead of everything it overwrites): no second copy of the table (1 GiB at a 1M context for ratio 2). Same values.
                um = getattr(ctx, "umask", None) is not None
                for a in range(0, L - Cc, GATE_ROWS):
                    b = min(L - Cc, a + GATE_ROWS)
                    piece = ttnn.slice(kt, [0, 0, a + Cc, 0], [U, 1, b + Cc, HEAD_DIM])
                    if um:
                        g = gate_user_state(ctx, piece, ttnn.slice(kt, [0, 0, a, 0], [U, 1, b, HEAD_DIM]))
                        ttnn.deallocate(piece)
                        piece = g
                    ttnn.experimental.slice_write(piece, kt, [0, 0, a, 0], [U, 1, b, HEAD_DIM], [1, 1, 1, 1])
                    ttnn.deallocate(piece)
                new = self.kvt.rm(lat)
                if um:
                    gated = gate_user_state(ctx, new, ttnn.slice(kt, [0, 0, L - Cc, 0], [U, 1, L, HEAD_DIM]))
                    ttnn.deallocate(new)
                    new = gated
                ttnn.experimental.slice_write(new, kt, [0, 0, L - Cc, 0], [U, 1, L, HEAD_DIM], [1, 1, 1, 1])
            else:
                body = ttnn.slice(kt, [0, 0, Cc, 0], [U, 1, L, HEAD_DIM])
                new = ttnn.concat([body, self.kvt.rm(lat)], dim=2)
                ttnn.deallocate(body)
                if getattr(ctx, "umask", None) is not None:
                    # the gate works on row slices of the table (a whole-table where holds the table 4-5 times at once: 5 x 64 MiB/bank at U=4, S_pad 131584 -> DRAM OOM); the slice
                    # [a, b) of the old table is read before it is overwritten and the new table is complete before the first write: exact
                    for a in range(0, L, GATE_ROWS):
                        b = min(L, a + GATE_ROWS)
                        n_s = ttnn.slice(new, [0, 0, a, 0], [U, 1, b, HEAD_DIM])
                        g = gate_user_state(ctx, n_s, ttnn.slice(kt, [0, 0, a, 0], [U, 1, b, HEAD_DIM]))
                        ttnn.deallocate(n_s)
                        ttnn.experimental.slice_write(g, kt, [0, 0, a, 0], [U, 1, b, HEAD_DIM], [1, 1, 1, 1])
                        ttnn.deallocate(g)
                else:
                    ttnn.experimental.slice_write(new, kt, [0, 0, 0, 0], [U, 1, L, HEAD_DIM], [1, 1, 1, 1])
            ttnn.deallocate(new)
        ix = self.indexer
        if ix is not None and ix.key_owner is None:  # key FIFO
            tab = ctx.lat_tabs[r] if r > 1 else ctx.tabs[True]
            if PS.enabled():
                ix.add_keys_single(lat_pre, tab, Cc, ctx)
            else:
                (ix.add_keys_dyn_sharded if ix.sh else ix.add_keys_dyn)(lat_pre, tab, Cc, ctx)
        full = self.kvt.rm(ttnn.concat([halo, kv], dim=2))
        if paged:
            ctx.pg.write_window(full)
        else:
            ttnn.experimental.slice_write(full, kt, [0, 0, L, 0], [U, 1, L + WINDOW + C, HEAD_DIM], [1, 1, 1, 1])
        ttnn.deallocate(full)
        if ix is not None:
            if PS.enabled():
                self.ids = ix.select_single(h, qr, ctx.tabs[True], C, ctx)
            else:
                self.ids = (ix.select_dyn_sharded if ix.sh else ix.select_dyn)(
                    h, qr, ctx.tabs[True], ctx.sp_vis[r], C, L, ctx=ctx
                )
            from models.demos.blackhole.deepseek_v41_flash.tt import trace_dump as _TD0

            _TD0.put("slots", self.ids)
            if getattr(ix, "keys", None) is not None:
                _TD0.put("keys", ix.keys)
            if paged:  # FIFO slots -> pool rows (one translation per (kv source, index source) pair)
                if getattr(self, "pids", None) is not None:
                    ttnn.deallocate(self.pids)
                self.pids = ctx.pg.translate(self.ids, r, pa.a.src_layer)
        ids = self.ids if ix is not None else self.idx_src.ids
        if paged:
            ids = self.pids if ix is not None else self.idx_src.pids
        from models.demos.blackhole.deepseek_v41_flash.tt import trace_dump as _TD

        _TD.put("ids", ids)
        win = ctx.sp_win[r]
        zero_heads = zeros_rm(self.md, [1, PAD_HEADS - LOCAL_HEADS, C, HEAD_DIM]) if qbufs is None else None
        outs = []
        retile_res = (
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([U, LOCAL_HEADS, C, HEAD_DIM]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.md,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if retile_on() and qbufs is None and not raw and _qpad_buf(self.md, C) is not None
            else None
        )  # (DSV41_PF_RETILE=1 only on the layout path of the unfused glue; the DSV41_FA_QPRE / DSV41_FA_POST paths keep their own buffers)
        ids_pre = None
        if paged and FA.on(
            "DSV41_FA_IDS"
        ):  # all U index rows [C,640] (window ids + selected ids, first-chunk compaction) in one program
            ids_pre = FA.ids_build(
                ctx.pg.win_b if getattr(ctx, "back", False) else ctx.pg.win,
                ids,
                ctx.sp_perm_b if getattr(ctx, "back", False) else ctx.sp_perm,
                U,
                C,
            )
        for u in range(U):
            pgw = ctx.pg.win_b if getattr(ctx, "back", False) else ctx.pg.win
            perm = ctx.sp_perm_b if getattr(ctx, "back", False) else ctx.sp_perm
            if ids_pre is not None:
                idx = ids_pre[u]
            elif (
                paged
                and retile_on()
                and os.environ.get("DSV41_PF_IDXBUILD", "0") == "1"
                and _SORT_OK[0]
                and C >= WINDOW
                and int(pgw.shape[2]) >= C
                and int(ids.shape[2]) >= C
            ):  # DSV41_PF_IDXBUILD=1: the 8-op index row build (slice / concat / gather / concat) as one generic_op (tt/pf_retile.py build_idx)
                from models.demos.blackhole.deepseek_v41_flash.tt import pf_retile

                idx = pf_retile.build_idx(pgw, ids, perm, u, C, window=WINDOW, topk=TOPK, perm_rows=WINDOW)
            else:
                wu = ttnn.slice(pgw, [u, 0, 0, 0], [u + 1, 1, C, WINDOW]) if paged else win
                if int(perm.shape[0]) > 1:  # per-slot perm (DSV41_PREFILL_UP_BATCH)
                    perm = ttnn.slice(perm, [u, 0, 0, 0], [u + 1, 1, int(perm.shape[2]), int(perm.shape[3])])
                idx = compact_rows(ttnn.concat([wu, ttnn.slice(ids, [u, 0, 0, 0], [u + 1, 1, C, TOPK])], dim=3), perm)
            if (
                os.environ.get("FA_DUMP_IDS") and not PS.CAPTURING[0] and u == 0
            ):  # diagnostics: the [C,640] row ids of device 0 (eager passes only)
                _DUMPN[0] += 1
                torch.save(
                    ttnn.to_torch(ttnn.get_device_tensors(idx)[0]).to(torch.int64),
                    f"{os.environ['FA_DUMP_IDS']}/ids_{_DUMPN[0]:04d}_r{pa.ratio}.pt",
                )
            qpad = None
            if qbufs is not None:
                qu = qbufs[u]
            elif (
                retile_res is not None
            ):  # DSV41_PF_RETILE=1: one op (tt/pf_retile.py) instead of slice + to_layout + slice_write
                from models.demos.blackhole.deepseek_v41_flash.tt import pf_retile

                qpad = _qpad_buf(self.md, C)
                pf_retile.q_to_pad(qh, u, qpad)
                qu = qpad
            else:
                qu = ttnn.to_layout(
                    ttnn.slice(qh, [u, 0, 0, 0], [u + 1, LOCAL_HEADS, C, HEAD_DIM]), ttnn.ROW_MAJOR_LAYOUT
                )
                qpad = _qpad_buf(self.md, C)
                if (
                    qpad is not None
                ):  # DSV41_PF_QPAD=1: write the 8 real heads into a persistent zero-padded [1,32,C,512] buffer instead of concatenating 24 zero heads
                    ttnn.experimental.slice_write(qu, qpad, [0, 0, 0, 0], [1, LOCAL_HEADS, C, HEAD_DIM], [1, 1, 1, 1])
                    ttnn.deallocate(qu)
                    qu = qpad
                else:
                    qu = ttnn.concat([qu, zero_heads], dim=1)
            o = ttnn.transformer.sparse_sdpa(
                qu,
                ctx.pg.pool.pool if paged else kt,
                idx,
                HEAD_DIM,
                kv_format=self.kvt.fmt,
                scale=pa.a.scale,
                k_chunk_size=pf_tune.sp_kc(pa.ratio, C, self.kvt.fmt == ttnn.transformer.SparseKVFormat.FP8_E4M3),
                compute_kernel_config=pa.ckc_sdpa,
                attention_sink=self.sink,
                **({} if paged else {"cache_batch_idx": u}),
            )
            FA.real_dump("o", o)
            if qbufs is None and qu is not qpad:
                ttnn.deallocate(qu)
            if ids_pre is None:
                ttnn.deallocate(idx)
            if raw:
                outs.append(o)
                continue
            if retile_res is not None:
                from models.demos.blackhole.deepseek_v41_flash.tt import pf_retile

                pf_retile.o_from_pad(o, retile_res, u)
            else:
                outs.append(
                    ttnn.to_layout(ttnn.slice(o, [0, 0, 0, 0], [1, LOCAL_HEADS, C, HEAD_DIM]), ttnn.TILE_LAYOUT)
                )
            ttnn.deallocate(o)
        if raw:
            _TD.put(
                "sdpa", ids
            )  # (keeps the numbering of the DSV41_PF_LAYER_DUMP buffers; the raw outputs are not a [U,8,C,512] tensor)
            return outs
        res = retile_res if retile_res is not None else (outs[0] if U == 1 else ttnn.concat(outs, dim=0))
        _TD.put("sdpa", res)
        return res


def attach_prefill_sparse(
    pas,
    idx_weights,
    users,
    max_tokens,
    c_max,
    attn_sinks,
    force=False,
    fp4_q=True,
    fp4_k=True,
    decode_indexers=None,
    enable=False,
    lazy=None,
):
    """Attach the sparse path to the ``DSV41PrefillAttention`` objects ``pas`` {layer id: pa} of a model (compressed layers only).
    idx_weights {layer: {wq_b, weights_proj, [wk, k_norm]}} of the index-source layers (``loader.load_layer(..., with_indexer=True)['indexer']``);
    attn_sinks {layer: [64] host tensor}; max_tokens: longest prompt (padded); c_max: largest chunk. Returns {layer: DSV41PrefillSparse}.
    """
    if (
        not enable and os.environ.get("DSV41_PF_SPARSE", "0") != "1"
    ):  # env-gated, default OFF (dense prefill attention, exact up to 512 compressed entries)
        return {}
    if lazy is None:
        lazy = lazy_tables_on()
    out, kvts = {}, {}
    last_idx_src, last_key_owner = None, None
    for L in sorted(pas):
        pa = pas[L]
        if not pa.compressed:
            continue
        a = pa.a
        owner = a if a.source is None else a.source
        if id(owner) not in kvts:
            kvts[id(owner)] = PrefillKV(pa.md, users, max_tokens // pa.ratio + 32, c_max, alloc=not lazy)
        indexer = None
        if L in idx_weights:
            w = idx_weights[L]
            dec = None if decode_indexers is None else decode_indexers.get(L)
            if "wk" in w:
                indexer = DSV41PrefillIndexer(
                    pa.md,
                    users,
                    pa.ratio,
                    max_tokens // pa.ratio + 32,
                    dec=dec,
                    w_idx=w,
                    freqs_cis=a.freqs_cis if hasattr(a, "freqs_cis") else None,
                    fp4_q=fp4_q,
                    fp4_k=fp4_k,
                    alloc_keys=not lazy,
                )
                last_key_owner = indexer
            else:
                indexer = DSV41PrefillIndexer(
                    pa.md,
                    users,
                    pa.ratio,
                    max_tokens // pa.ratio + 32,
                    dec=dec,
                    w_idx=w,
                    freqs_cis=None,
                    key_owner=last_key_owner,
                    fp4_q=fp4_q,
                    fp4_k=fp4_k,
                )
        sp = DSV41PrefillSparse(pa, kvts[id(owner)], indexer=indexer, idx_src=last_idx_src, force=force)
        sp.set_sink(attn_sinks[L])
        if (
            lazy
        ):  # the state ``free_dyn`` leaves: ``ensure_eager`` (eager path only) allocates the tables at the sizes recorded above
            sp.kvt = None
        if indexer is not None:
            last_idx_src = sp
        pa.sparse = sp
        out[L] = sp
    return out
