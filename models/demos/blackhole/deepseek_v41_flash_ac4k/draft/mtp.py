# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bind all proposal widths to a single drafter and publish only the accepted history."""

import copy
import os

import torch

import ttnn

from ..device_head import embed_lookup as _embed_lookup
from ..ops import draft_history
from ..upstream.flash.tt import draft_fused as _DF
from ..upstream.flash.tt import fzd as _FZD
from ..upstream.flash.tt.attention import HEAD_DIM
from ..upstream.flash.tt.loader import rope_freqs
from ..upstream.flash.tt.mhc import _odd_t
from . import BLOCK, L_D, NOISE_ID
from .inputs import prepare_rows
from .layer import DraftAttention, DraftLayer
from .markov import select_proposals
from .state import DraftState


class DSparkDrafter:
    def __init__(
        self,
        md,
        mesh_config,
        ccl,
        stage_w,
        embed_weight,
        head,
        users_per_row=4,
        n=2,
        bfp8_main=True,
        max_pos=256,
        share_rope=None,
        draft_head=None,
    ):
        """stage_w: [load_mtp_stage(0), (1), (2)]; embed_weight: the backbone's device embedding table [vocab, 5120] (bf16 row-major, replicated);
        head: the backbone's ``DSV41DeviceHead`` (tied LM head weight + sampling); n = verify rows per user (1 + k)."""
        self.md, self.mesh_config, self.ccl, self.head = md, mesh_config, ccl, head
        self.verify_ring_j = None
        self.projection = self.blocks = self.packet_head = None
        self.rows, self.cols = tuple(md.shape)
        self.U, self.n = users_per_row, n
        self.T_d, self.T_v = BLOCK * users_per_row, users_per_row * n
        U, T_d, T_v = self.U, self.T_d, self.T_v
        rep = ttnn.ReplicateTensorToMesh(md)

        def up(t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, mapper=None):
            return ttnn.from_torch(
                t.contiguous(),
                device=md,
                dtype=dt,
                layout=lay,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper or rep,
            )

        self._up = up
        freqs = rope_freqs(0, max_pos)
        # DSV41_DRAFT_ATTN_WDT=bf16 (numerics probe, default off): the attention weights of the 3 stages in bf16 instead of bfp8 (the verify layers keep DSV41_ATTN_WDT)
        _wd = os.environ.get("DSV41_DRAFT_ATTN_WDT")
        _old = os.environ.get("DSV41_ATTN_WDT")
        if _wd:
            os.environ["DSV41_ATTN_WDT"] = _wd
        try:
            self.attn = [DraftAttention(md, mesh_config, ccl, w["attn"], freqs, U, n) for w in stage_w]
        finally:
            if _wd:
                if _old is None:
                    os.environ.pop("DSV41_ATTN_WDT", None)
                else:
                    os.environ["DSV41_ATTN_WDT"] = _old
        self.state = DraftState(md, self.attn[0], U, n, max_pos=max_pos, share_rope=share_rope)
        self.layers, bufs = [], None
        for a, w in zip(self.attn, stage_w):
            layer = DraftLayer(md, mesh_config, ccl, a, w["norms"], w["mhc"], w["moe"], T_d, moe_buffers=bufs)
            if bufs is None:
                bufs = layer.moe.decode.buffers
            layer.mhc_pool_tag = "mtp"
            self.layers.append(layer)
        w0 = stage_w[0]
        wdt = (
            ttnn.bfloat8_b if (bfp8_main and os.environ.get("DSV41_DRAFT_MAIN_BF16", "0") != "1") else ttnn.bfloat16
        )  # DSV41_DRAFT_MAIN_BF16=1: numerics probe
        self.main_proj_sh = None
        if os.environ.get("DSV41_DRAFT_MAINPROJ_SHARD", "0") == "1":
            self.main_proj = None
            self.main_proj_sh = up(
                w0["main_proj"].T.reshape(1, 1, 3 * 5120, 5120),
                wdt,
                mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(self.rows, self.cols)),
            )
        else:
            self.main_proj = up(w0["main_proj"].T.reshape(1, 1, 3 * 5120, 5120), wdt)
        self.main_norm = up(w0["main_norm"].reshape(1, 1, 1, 5120))
        self.wkv_cat = up(
            torch.cat([w["attn"]["wkv"].T for w in stage_w], dim=1).reshape(1, 1, 5120, 3 * HEAD_DIM), wdt
        )
        self.ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        w2 = stage_w[2]
        self.norm_w = up(w2["norm"].reshape(1, 1, 1, 5120))
        self.embed_w = embed_weight
        # The ordered selector canonicalizes negative zero. Do it once at the
        # BF16 load boundary, preserving every other bit of the only table.
        markov_bits = w2["markov_embed"].bfloat16().contiguous().view(torch.int16)
        embedding = markov_bits.masked_fill(markov_bits == -32768, 0).view(torch.bfloat16)
        self.embed_m = up(embedding, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.head_m = up(
            w2["markov_head"].T.reshape(1, 1, 256, -1),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(self.rows, self.cols)),
        )  # vocab-sharded over the columns
        # DSV41_DRAFT_HEAD_BF16=1 (default off, numerics-changing, +88 MB per device): the draft logits come from a bf16 copy of the LM head instead of the shared bfp8 one (the verify head is unchanged)
        self.head_w_d = None
        bg = os.environ.get(
            "DSV41_DRAFT_BIAS_GRID", ""
        )  # "YxX": core grid of the markov-bias matmul (default: the matmul picks; bit-identical, K = 256 is not split)
        self._bias_kw = {"core_grid": ttnn.CoreGrid(y=int(bg.split("x")[0]), x=int(bg.split("x")[1]))} if bg else {}
        if draft_head is not None:
            hw = draft_head
            self.head_w_d = ttnn.from_torch(
                hw.t().contiguous().reshape(1, 1, hw.shape[1], hw.shape[0]).to(torch.bfloat16),
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(self.rows, self.cols)),
            )
        cw = w2["conf"].reshape(-1)  # [5376] = [x (5120) | markov_embed (256)]

        def pad(v):
            return torch.nn.functional.pad(v.reshape(-1, 1), (0, 31))

        conf_bf = os.environ.get("DSV41_DRAFT_CONF_RM", "1") == "1" and _DF.flag("DSV41_DRAFT_CONFBF")
        conf_type = ttnn.bfloat16 if conf_bf else ttnn.float32
        self.conf_x = up(pad(cw[:5120]).reshape(1, 1, 5120, 32), conf_type)
        self.conf_m = up(pad(cw[5120:]).reshape(1, 1, 256, 32), conf_type)
        if conf_bf:
            self._cbf = (self.conf_x, self.conf_m)
        self.pre0 = up(torch.tensor([1.0, 0, 0, 0]).repeat(T_d, 1, 1, 1), ttnn.float32)
        # T_d = 5..7 rows (B=4: one user per mesh row): the 3 stages keep the stream padded to Tp = 8 rows (the mHC kernels' row count), see DSV41Layer.forward
        self.Tp = _odd_t(T_d) if os.environ.get("DSV41_DRAFT_KEEP_PAD", "1") == "1" else None
        if self.Tp:
            Tp = self.Tp
            self.pre0p = up(torch.tensor([1.0, 0, 0, 0]).repeat(Tp, 1, 1, 1), ttnn.float32)
            self.tok_pad = ttnn.from_torch(
                torch.full((Tp - T_d, 1), NOISE_ID, dtype=torch.int32),
                device=md,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep,
            )
            self.me_pad = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.float32)
            self.me_pad_rm = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.ucfg_v = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(T_v, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def _compact_state(self):
        return _DF.flag("DSV41_DRAFT_STATEFUSE") and self.state.rope is not None and not self.state.rope.sharded

    def _main_proj(self, hidden):
        """Use the TP8 tap gather for short rows and the model collective for larger seeds."""
        if self.main_proj_sh is None:
            return ttnn.matmul(
                hidden,
                self.main_proj,
                compute_kernel_config=self.ckc,
                core_grid=ttnn.CoreGrid(y=8, x=8),
                dtype=ttnn.bfloat16,
            )
        short = self.blocks is not None and tuple(self.md.shape) == (4, 8) and int(hidden.shape[2]) <= 32
        gy, gx = map(int, os.environ.get("DSV41_DRAFT_MP_GRID", "2x10").split("x"))
        part = ttnn.matmul(
            hidden,
            self.main_proj_sh,
            compute_kernel_config=self.ckc,
            core_grid=ttnn.CoreGrid(y=gy, x=gx),
            dtype=ttnn.bfloat16,
            **({"memory_config": ttnn.L1_MEMORY_CONFIG} if short else {}),
        )
        if not short:
            return self.mesh_config.allgather(part, self.ccl, axis=1, dim=3)
        from ..ops.tp8 import gather_draft_taps

        return gather_draft_taps(part)

    def uses_control_rows(self, ctrl):
        """B4 and B8 sampling may consume position column 1 directly from the release's control rows."""
        return (
            self.U in (1, 2)
            and self.n in (4, 6)
            and self.verify_ring_j is not None
            and self._compact_state()
            and _DF.flag("DSV41_DRAFT_NORMS")
            and _DF.wm_rows_fused(self.T_v)
            and tuple(ctrl.shape) in ((self.T_v, 2), (self.T_v, 32))
            and _DF.ctrl_split_ok(ctrl, self.T_v)
        )

    def write_main_full(self, hidden, pos, f_next=None):
        if f_next is not None:
            verify, draft = self.state.build_both(pos, self._f_rows(f_next))
            self._pos_v = pos
            self._pending_d = (f_next, draft)
            return self.write_main(hidden, verify)
        if self.verify_ring_j is None or not self._compact_state():
            return self.write_main(hidden, self.state.build_verify(pos))
        rows = self.T_v
        if self.U in (1, 2, 4) and self.n in (4, 6) and _DF.flag("DSV41_DRAFT_NORMS") and _DF.wm_rows_fused(rows):
            # Maintain the original TP8 projection and normalization order.
            # This writer rotates only the KV rows, without dummy query heads.
            projection = self._main_proj(hidden)
            x = _DF.row_norm(projection, self.main_norm, rows, [(0, 160, 16)])[0]
            joint = self._wkv(x)
            layers = _DF.row_norm(joint, self._kv_gamma(), rows, [(16 * i, 16, 4) for i in range(3)])
            tables = self.state.rope.t
            draft_history.publish(
                layers,
                [a.cache for a in self.attn],
                pos,
                tables["C"],
                tables["S"],
                self.verify_ring_j,
                activity=self.blocks.activity if self.blocks is not None and self.blocks.users == self.U else None,
            )
        else:
            self.write_main(hidden, prepare_rows(self.state, pos))

    def draft_full(self, t_next, f_next):
        if not self._compact_state() or getattr(self, "_pending_d", None) is not None:
            pre, self._pre_tok = getattr(self, "_pre_tok", None), None
            self._emb_guest = pre is not None and pre[0] is t_next
            tokens = pre[1] if self._emb_guest else ttnn.concat([t_next, self._noise_rows()], dim=0)
            pending, self._pending_d = getattr(self, "_pending_d", None), None
            state = pending[1] if pending is not None and pending[0] is f_next else None
            rows = None if state is not None and _FZD.on("GLUE") else self._f_rows(f_next)
            result = self.draft(tokens, rows, st=state)
        elif self.blocks is not None and self.blocks.users == self.U:
            tokens, xb = self.blocks.run(self, t_next, f_next)
            result = self._predict(tokens, xb)
        else:
            tokens, state = prepare_rows(self.state, f_next, token=t_next)
            result = self.draft(tokens, None, st=state)
        self.conf_q = self._conf_quant(result["conf"])
        ids = result.get("drafts")
        return result, ids if ids is not None else ttnn.concat(result["tokens"], dim=0)

    def write_main(self, hidden, st_v):
        """hidden [1,1,T_v,15360] bf16 tile (concat of the means of the 4 streams at the INPUT of backbone layers 37/38/39 for the verify rows);
        st_v = state.build_verify(pos_v)."""
        if self.verify_ring_j is not None:
            # Inactive users must never overwrite their ring rows.
            st_v = dict(st_v, ring_j=self.verify_ring_j)
        T = self.T_v
        mp = self._main_proj(hidden)
        norms = _DF.flag("DSV41_DRAFT_NORMS") and _DF.row_norm_ok(mp, T)
        if norms:
            main_x = _DF.row_norm(mp, self.main_norm, T, [(0, 160, 16)])[0]
        else:
            main_x = ttnn.rms_norm(mp, weight=self.main_norm, epsilon=1e-20)
        kvc = self._wkv(main_x)
        kvs = None
        if norms and _DF.row_norm_ok(kvc, T):
            kvs = _DF.row_norm(kvc, self._kv_gamma(), T, [(16 * s, 16, 4) for s in range(len(self.attn))])
        if kvs is not None and _FZD.on("WM") and _DF.wm_rows_fused(T) and _DF.flag("DSV41_DRAFT_KVW"):
            # DSV41_FZD_WM: the stages' qk_heads side by side in one program, then their cache-row writes in one (same kernels and jobs)
            rows = _FZD.qk_heads_many(list(kvs), self._zero_q(T), st_v["Ch"], st_v["Sh"], T)
            for kv in kvs:
                ttnn.deallocate(kv)
            _FZD.kv_rows_write_many(
                [
                    (a.cache, r, st_v["ring_j"], a.pt_v, [[u * a.n + j for j in range(a.n)] for u in range(a.U)])
                    for a, r in zip(self.attn, rows)
                ]
            )
            return
        for s, a in enumerate(self.attn):
            if kvs is not None:
                kv = kvs[s]
            else:
                kv = ttnn.rms_norm(
                    ttnn.slice(kvc, [0, 0, 0, s * HEAD_DIM], [1, 1, T, (s + 1) * HEAD_DIM]),
                    weight=a.kv_norm,
                    epsilon=1e-20,
                )
            if _DF.wm_rows_fused(T):
                # row 0 of qk_heads' tile row t = the rope_inplace rotation of kv row t (the q rows are zeros, not read by the cache writes)
                from ..upstream.flash.tt.attn_pre import qk_heads

                rows = qk_heads(kv, self._zero_q(T), st_v["Ch"], st_v["Sh"], T)
                ttnn.deallocate(kv)
            else:
                rm = ttnn.reshape(ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT), [1, T, 1, HEAD_DIM])
                rows = ttnn.to_layout(
                    ttnn.pad(rm, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0), ttnn.TILE_LAYOUT
                )  # [1,T,32,512], row 0 valid
                rows = a._rope_heads(
                    rows,
                    st_v["Ch"],
                    st_v["Sh"],
                    fused_users=T if os.environ.get("DSV41_DRAFT_WM_FUSED_ROPE", "0") == "1" else None,
                )  # fused: the partial-RoPE program of the decode attention in place of multiply + 512x512 matmul + addcmul (~55 us per stage)
            if _DF.flag("DSV41_DRAFT_KVW"):
                U, n = a.U, a.n
                _DF.kv_rows_write(
                    a.cache, rows, st_v["ring_j"], a.pt_v, [[u * n + j for j in range(n)] for u in range(U)]
                )
            else:
                a.write_main_rows(ttnn.to_memory_config(rows, self.ucfg_v), st_v["ring_j"])

    def draft(self, tok_rows, f_rows, st=None):
        """tok_rows [T_d,1] uint32 row-major: draft block input ids (row i*U+u: t_u for i = 0, the noise id otherwise); f_rows [T_d] int32: frontier
        position per row. -> dict(tokens=[5 x [U,1] uint32 draft tokens d_1..d_5], logits=[5 x [1,1,U,V/cols] fp32 markov-biased], conf [1,1,T_d,32] fp32).
        """
        T = self.T_d
        st = st if st is not None else self.state.build_draft(f_rows)
        Tp = self.Tp
        if Tp:  # padded stream: embedding rows of the Tp token ids (pad rows = noise ids)
            tok8 = ttnn.concat([tok_rows, self.tok_pad], dim=0)
            if (
                os.environ.get("DSV41_DRAFT_X_RM", "1") == "1"
            ):  # 4 streams = 4 copies of the row, built in row-major (copy) and tilized once as fp32
                e = ttnn.reshape(
                    _embed_lookup(self.embed_w, tok8, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                    [Tp, 1, 1, 5120],
                )
                x = ttnn.to_layout(ttnn.concat([e, e, e, e], dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32)
            else:
                emb = _embed_lookup(self.embed_w, tok8, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)  # [Tp,1,5120]
                x = ttnn.repeat(ttnn.typecast(ttnn.reshape(emb, [Tp, 1, 1, 5120]), ttnn.float32), [1, 1, 4, 1])
            pre = self.pre0p
        elif _DF.flag("DSV41_DRAFT_STREAM4") and _DF.stream4_ok(self.embed_w, tok_rows):
            x = _DF.stream4(self.embed_w, tok_rows)
            pre = self.pre0
        elif os.environ.get("DSV41_DRAFT_X_RM2", "0") == "1":
            # bit-identical to the branch below: the 4 stream copies are built in row-major (bf16 table rows are exact in fp32) and tilized once as fp32 (the typecast + 3 repeats of the tile path are ~130 us)
            e = ttnn.reshape(
                _embed_lookup(self.embed_w, tok_rows, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                [T, 1, 1, 5120],
            )
            x = ttnn.to_layout(ttnn.concat([e, e, e, e], dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32)
            pre = self.pre0
        else:
            emb = _embed_lookup(self.embed_w, tok_rows, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)  # [T,1,5120]
            x = ttnn.repeat(ttnn.typecast(ttnn.reshape(emb, [T, 1, 1, 5120]), ttnn.float32), [1, 1, 4, 1])
            pre = self.pre0
        for layer in self.layers:
            x, pre = layer.forward(x, pre, st)
        R = (
            Tp or T
        )  # rows carried to the end (the pad rows are independent of the real ones; every consumer takes the first T rows)
        if os.environ.get("DSV41_DRAFT_HEAD_COLLAPSE", "0") == "1" and R <= 32:
            # hc_pre collapse + bf16 rounding in the mHC collapse program (same maths as the matmul below; no [R,1,1,D] -> [1,1,R,D] retile)
            from ..upstream.flash.tt.mhc_collapse import mhc_collapse

            xb = mhc_collapse(x, pre)[0]
        else:
            y = ttnn.matmul(pre, x, compute_kernel_config=self.ckc)  # hc_pre -> [Tp or T,1,1,D]
            xb = ttnn.typecast(
                ttnn.reshape(y, [1, 1, R, 5120]), ttnn.bfloat16
            )  # pre-norm (the confidence head reads this)
        return self._predict(tok_rows, xb)

    def normalize(self, xb):
        R = int(xb.shape[2])
        if _DF.flag("DSV41_DRAFT_NORMS") and _DF.row_norm_ok(xb, R):
            return _DF.row_norm(xb, self.norm_w, R, [(0, 160, 16)])[0]
        return ttnn.rms_norm(xb, weight=self.norm_w, epsilon=1e-20)

    def _predict(self, tok_rows, xb):
        R = int(xb.shape[2])
        xn = self.normalize(xb)
        hw_d = self.head.head_w if self.head_w_d is None else self.head_w_d
        ckc_d = self.head.ckc if self.head_w_d is None else self.ckc
        rm_mode = os.environ.get("DSV41_DRAFT_SAMPLE_RM", "1") == "1"
        lrm = None
        if self.projection is not None and self.projection.rows == R and rm_mode:
            lrm = self.projection.run(xn)
        elif rm_mode and os.environ.get("DSV41_XMM_DRAFT_HEAD", "0") == "1":
            # DSV41_XMM_DRAFT_HEAD=1 (default off, bit-identical): the exact skinny matmul writes the row-major logits directly (no to_layout)
            lrm = _DF.xmm_matmul("draft_head", xn, hw_d, ckc_d, ttnn.float32, out_rm=True)
        if lrm is not None:
            logits = lrm
        else:
            logits = ttnn.matmul(xn, hw_d, compute_kernel_config=ckc_d, dtype=ttnn.float32)  # [1,1,R,V/cols]
        return select_proposals(self, tok_rows, xb, logits, row_major=rm_mode)

    def _wkv(self, main_x):
        """main_x [1,1,T,5120] bf16 -> the kv rows of the 3 stages [1,1,T,1536] bf16. DSV41_XMM_WKV=1 (default off, bit-identical): the exact
        skinny matmul over all 48 column tiles (HiFi4 / fp32 / no L1 acc = the spill path, see draft_fused.xmm_spill).
        """
        if _DF.flag("DSV41_XMM_WKV"):
            o = _DF.xmm_spill("draft_wkv", main_x, self.wkv_cat, self.ckc, ttnn.bfloat16)
            if o is not None:
                return o
        return ttnn.matmul(
            main_x, self.wkv_cat, compute_kernel_config=self.ckc, core_grid=ttnn.CoreGrid(y=2, x=8), dtype=ttnn.bfloat16
        )

    def seed_from_taps(self, hidden, pos, perm, keep):
        """Seed the rings of this drafter (U users per mesh row) from the prefill taps (tt/prefill_taps.py) instead of a replay of the prompt tail through the verify trace.
        ``hidden`` [1,1,M,15360] bf16 tile, M = TAP_ROWS * U, user-major rows (``u * 128 + slot``): the concat of the stream means at the input of layers 37 / 38 / 39 of the position held by
        (user u, stash slot); ``pos`` int32 [M] row-major: that position (RoPE row); ``perm`` bf16 [U,1,L_D,128]: 1 at [u, ring slot (position % 160), stash slot] of every row to write, 0 elsewhere;
        ``keep`` bf16 [U,1,L_D,512]: 0 on the ring slots written, 1 elsewhere. The same maths as ``write_main`` over all rows at once (main_proj, norm, wkv, kv_norm, RoPE), then the rows are
        moved to their ring slots with ONE selection matmul per stage (exact: every output row has at most one non-zero term) and merged into the cache in place.
        """
        M, U = int(hidden.shape[2]), self.U
        mp = self._main_proj(hidden)
        main_x = ttnn.rms_norm(mp, weight=self.main_norm, epsilon=1e-20)
        kvc = self._wkv(main_x)
        ttnn.deallocate(mp)
        ttnn.deallocate(main_x)
        st = self.state
        idx = ttnn.typecast(ttnn.reshape(pos, [M, 1]), ttnn.uint32)
        C, S = st._rows("C", idx, [1, 1, M, HEAD_DIM]), st._rows("S", idx, [1, 1, M, HEAD_DIM])
        for s, a in enumerate(self.attn):
            kv = ttnn.rms_norm(
                ttnn.slice(kvc, [0, 0, 0, s * HEAD_DIM], [1, 1, M, (s + 1) * HEAD_DIM]), weight=a.kv_norm, epsilon=1e-20
            )
            kv = ttnn.addcmul(
                ttnn.multiply(kv, C), a._lin(kv, a.Pf, "SWO"), S
            )  # RoPE of the rows (same maths as ``_rope_heads``)
            new = ttnn.matmul(
                perm, ttnn.reshape(kv, [U, 1, M // U, HEAD_DIM]), compute_kernel_config=self.ckc, dtype=ttnn.bfloat16
            )
            ttnn.copy(ttnn.add(ttnn.multiply(a.cache, keep), new), a.cache)
            ttnn.deallocate(new)
        ttnn.deallocate(kvc)

    def view_users(self, Ub):
        """The same drafter (weights, rings) for the first Ub < U users of every mesh row (the load-based decode buckets, tt/spec_model.py ``Ub``): T_d = 5 Ub draft rows, T_v = Ub n verify rows,
        own T-dependent state (attention page tables, position vectors, MoE views with batch T_d and their scratch buffers, the pad / noise rows). The ring caches are SHARED (one page per user),
        so the rings seeded through the full drafter serve the users u < Ub with no copy."""
        if Ub == self.U:
            return self
        assert 1 <= Ub < self.U
        v = copy.copy(self)
        v.U = Ub
        v.T_d, v.T_v = BLOCK * Ub, Ub * self.n
        T_d, T_v = v.T_d, v.T_v
        _vd = lambda tag: (
            print(  # DSV41_MEMLOG=1: DRAM per bank after each part of the view
                f"DRAFTVIEW Ub={Ub} {tag}: {ttnn.get_memory_view(self.md, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank / 2**20:.2f} MiB/bank",
                flush=True,
            )
            if os.environ.get("DSV41_MEMLOG") == "1"
            else None
        )
        _vd("start")
        v.attn = [a.view_users(Ub) for a in self.attn]
        _vd("attn views")
        v.state = self.state.view_users(Ub, v.attn[0])
        _vd("state")
        v.layers, bufs = [], None
        for layer, a in zip(self.layers, v.attn):
            mv, bufs = layer.moe.view_batch(T_d, bufs)
            _vd("moe view_batch")
            lv = layer.view_users(a, mv, T_d)
            if not v.layers:
                lv.moe.warmup()  # compile pass of the new batch with the L1 hole, before any trace exists
                _vd("moe warmup")
            v.layers.append(lv)
        _vd("layers")
        up = self._up
        v.pre0 = up(torch.tensor([1.0, 0, 0, 0]).repeat(T_d, 1, 1, 1), ttnn.float32)
        v.Tp = _odd_t(T_d) if os.environ.get("DSV41_DRAFT_KEEP_PAD", "1") == "1" else None
        if v.Tp:
            Tp = v.Tp
            rep_ = ttnn.ReplicateTensorToMesh(self.md)
            v.pre0p = up(torch.tensor([1.0, 0, 0, 0]).repeat(Tp, 1, 1, 1), ttnn.float32)
            v.tok_pad = ttnn.from_torch(
                torch.full((Tp - T_d, 1), NOISE_ID, dtype=torch.int32),
                device=self.md,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep_,
            )
            v.me_pad = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.float32)
            v.me_pad_rm = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        v.ucfg_v = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(T_v, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        v._noise = None
        v._pending_d = None
        v.conf_q = None
        return v

    def view_n(self, n):
        """The same drafter (weights, rings, MoE buffers) for ANOTHER verify block size n (rows U*n): used by the adaptive-length spec runners that share one drafter."""
        if n == self.n:
            return self
        v = copy.copy(self)
        v.n, v.T_v = n, self.U * n
        v.attn = [a.view_n(n) for a in self.attn]
        v.state = self.state.view_n(n)
        v.ucfg_v = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(v.T_v, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        return v

    def _kv_gamma(self):
        """[1,1,1,3*512] bf16 TILE: the kv_norm weights of the 3 stages side by side (the columns of wkv_cat), built on first use: the eager compile
        pass runs before any trace capture."""
        if getattr(self, "_kvg", None) is None:
            self._kvg = ttnn.concat([a.kv_norm for a in self.attn], dim=3)
        return self._kvg

    def _conf_bf(self):
        """(conf_x, conf_m) as bf16 (exact: the checkpoint stores the confidence weights as bf16), built on first use: the eager compile pass runs
        before any trace capture."""
        if getattr(self, "_cbf", None) is None:
            self._cbf = (ttnn.typecast(self.conf_x, ttnn.bfloat16), ttnn.typecast(self.conf_m, ttnn.bfloat16))
        return self._cbf

    def _zero_q(self, T):
        """[1,1,T,4096] bf16 zeros (the q input of qk_heads in write_main), created on first use: the eager compile pass runs before any trace capture."""
        zq = self.__dict__.setdefault("_zq", {})
        if T not in zq:
            zq[T] = self._up(torch.zeros(1, 1, T, 8 * HEAD_DIM), ttnn.bfloat16)
        return zq[T]

    def _f_rows(self, f_next):
        return ttnn.reshape(ttnn.concat([f_next] * BLOCK, dim=0), [BLOCK * self.U])

    def pre_stream(self, t_next):
        """DSV41_FZD_EMBG (split tail, before write_main_full): the draft rows' token ids and their stream4 embedding posted as a guest of
        draft_state (fzd.emb_guest); draft_full / draft reuse them"""
        self._pre_tok = None
        if not _FZD.on("EMBG") or self.Tp or not _DF.flag("DSV41_DRAFT_STREAM4"):
            return
        tok_rows = ttnn.concat([t_next, self._noise_rows()], dim=0)
        if _FZD.emb_guest(self.md, self.embed_w, tok_rows):
            self._pre_tok = (t_next, tok_rows)

    def _noise_rows(self):
        if getattr(self, "_noise", None) is None:
            self._noise = ttnn.from_torch(
                torch.full((4 * self.U, 1), NOISE_ID, dtype=torch.int32),
                device=self.md,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
        return self._noise

    def _conf_quant(self, conf):
        """conf [1,1,T_d,32] fp32 (col 0 = the confidence logit of draft row i*U+u) -> uint32 [1, 5U] = round(65535 * sigmoid(logit)), same row order as the drafts."""
        if _DF.flag("DSV41_DRAFT_CONFQ") and _DF.conf_quant_ok(conf, self.T_d):
            return _DF.conf_quant(conf, self.T_d, 65535.0)
        c = ttnn.slice(conf, [0, 0, 0, 0], [1, 1, self.T_d, 1])
        q = ttnn.multiply(ttnn.sigmoid(c), 65535.0)
        q = ttnn.typecast(ttnn.to_layout(ttnn.reshape(q, [self.T_d, 1]), ttnn.ROW_MAJOR_LAYOUT), ttnn.uint32)
        return ttnn.reshape(q, [1, self.T_d])


class ChunkedDrafter:
    """The drafter for more than 6 users per mesh row: the mHC / router kernels take at most 32 token rows, and a draft block has 5 rows per user, so the users are split
    into chunks of ``Uc`` users. The chunks SHARE every weight and the MoE blocks (same shapes); each chunk has its own attention rings. ``base`` is a DSparkDrafter
    built for Uc users per mesh row."""

    def __init__(self, base, n_chunks):
        self.base, self.G, self.n = base, n_chunks, base.n
        self.Uc, self.U = base.U, base.U * n_chunks
        self.md = base.md
        self.subs = [base]
        for _ in range(n_chunks - 1):
            sub = copy.copy(base)
            sub.attn, sub.layers = [], []
            for a, layer in zip(base.attn, base.layers):
                a2 = copy.copy(a)
                a2.cache = a._up(torch.zeros(base.U, 1, L_D, HEAD_DIM))  # own ring, shared weights / page tables
                l2 = copy.copy(layer)
                l2.attention = a2
                sub.attn.append(a2)
                sub.layers.append(l2)
            self.subs.append(sub)
        self.attn = [a for sub in self.subs for a in sub.attn]

    def view_n(self, n):
        if n == self.n:
            return self
        v = copy.copy(self)
        v.n = n
        v.subs = [sub.view_n(n) for sub in self.subs]
        return v

    def first(self, g):
        """The drafter of the first ``g`` chunks (users u < g * Uc of every mesh row): the SAME weights and rings as this one (a decode bucket of the spec runner, tt/spec_model.py)."""
        assert 1 <= g <= self.G
        v = copy.copy(self)
        v.G, v.U, v.subs = g, self.Uc * g, self.subs[:g]
        v.attn = [a for sub in v.subs for a in sub.attn]
        return v

    def write_main_full(self, hidden, pos, f_next=None):
        Tc = self.Uc * self.n
        for c, sub in enumerate(self.subs):
            h = ttnn.slice(hidden, [0, 0, c * Tc, 0], [1, 1, (c + 1) * Tc, hidden.shape[3]])
            p = ttnn.slice(pos, [c * Tc], [(c + 1) * Tc])
            sub.write_main(h, sub.state.build_verify(p))

    def draft_full(self, t_next, f_next):
        Uc = self.Uc
        outs = []
        for c, sub in enumerate(self.subs):
            t = ttnn.slice(t_next, [c * Uc, 0], [(c + 1) * Uc, 1])
            f = ttnn.slice(f_next, [c * Uc, 0], [(c + 1) * Uc, 1])
            outs.append(sub.draft_full(t, f))
        drafts = ttnn.concat(
            [ttnn.concat([o[0]["tokens"][i] for o in outs], dim=0) for i in range(BLOCK)], dim=0
        )  # [5U,1] block-index-major over ALL users
        cq = [ttnn.reshape(sub.conf_q, [BLOCK, Uc]) for sub in self.subs]  # per chunk [5, Uc]
        self.conf_q = ttnn.reshape(ttnn.concat(cq, dim=1) if len(cq) > 1 else cq[0], [1, BLOCK * self.U])
        return outs[-1][0], drafts
