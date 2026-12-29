# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import copy
import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF
from models.demos.blackhole.deepseek_v41_flash.tt import mtp as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM, NH
from models.demos.blackhole.deepseek_v41_flash.tt.loader import rope_freqs
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC, _odd_t
from models.demos.blackhole.deepseek_v41_flash.tt.mtp import (
    BLOCK,
    CONFIG_PATH,
    N_ROUTED,
    NOISE_ID,
    RING,
    TOPK,
    DraftGate,
    DraftState,
    _l1v,
    _ucfg_rows,
)
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_v2 import DSV41SharedExpertV2 as DSV41SharedExpert

from ..attention import DSV41Attention
from ..device_head import embed_lookup as _embed_lookup
from ..galaxy_topology import ep4_etp8_enabled
from ..layer import DSV41Layer
from ..ops import attn_fused, draft_history
from ..ops.moe.draft import DraftExperts
from ..ops.moe.ep4_routing import build_ep4_expert_state
from ..spec_attention import _PagedMixin
from .inputs import prepare_rows
from .markov import select_proposals
from .weights import load_mtp_moe as load_mtp_moe  # noqa: F401


class DraftMoEBlock(_tt.DraftMoEBlock):
    def __init__(self, md, weights, batch_per_device, topology=ttnn.Topology.Linear, buffers=None):
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import clamp_text

        from ..moe_block import DSV41MoEBlock, DSV41MoEDecode, load_moe_decode_config

        text = clamp_text(CONFIG_PATH.read_text(), "mtp")
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {batch_per_device} ", 1)
        text = text.replace("num_routed_experts: 384", f"num_routed_experts: {N_ROUTED}").replace(
            "select_experts_k: 6", f"select_experts_k: {TOPK}"
        )
        text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
            "  shared_expert_ids_to_devices: fully_replicated\n", ""
        )
        cfg = load_moe_decode_config(text, topology, md)
        mesh_shape = tuple(md.shape)
        if cfg.mesh_shape != mesh_shape:
            cfg = cfg.with_mesh_shape(mesh_shape)
        if cfg.batch_per_device != batch_per_device:
            cfg = cfg.model_copy(update={"batch_per_device": batch_per_device})
        if cfg.num_fast_reduce_outputs == 1:
            cfg = cfg.model_copy(
                update={"reduce": cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})}
            )
        self.md, self.decode_config = md, cfg
        self.gate = DraftGate(md, weights["gate_weight"], weights["gate_bias"])
        dec_cls = DSV41MoEDecode
        if (
            os.environ.get("DSV41_DRAFT_MOE_TAIL", "0") == "1"
        ):  # fused tilize + fast_reduce tail (moe_tail.py) as in the 384-expert decode MoE (K = 3 here), T_d < 32 rows
            from ..moe_block import _TailDecode

            dec_cls = _TailDecode
        if ep4_etp8_enabled():
            state = build_ep4_expert_state(md, weights, N_ROUTED)
            if hasattr(state, "splitk_weights"):
                self.decode = DraftExperts(md, cfg, self.gate, state, batch_per_device, buffers)
                return
            self.decode = DSV41MoEBlock._weightless_decode(md, cfg, buffers, expert_state=state, decode_class=dec_cls)
        else:
            self.decode = dec_cls(
                mesh_device=md,
                config=cfg,
                torch_w0=weights["w0"],
                torch_w1=weights["w1"],
                torch_w2=weights["w2"],
                weight_cache_dir=weights.get("cache_dir"),
                buffers=buffers,
            )
        self.decode._mesh = md  # (_TailDecode.forward: the column tensor of the fused tail)

    def forward(self, tt_x_gate, tt_x_tokens, forced_routing=None, fold=None, ft_defer=False):
        if forced_routing is None or not isinstance(self.decode, DraftExperts):
            return super().forward(tt_x_gate, tt_x_tokens, forced_routing, fold=fold, ft_defer=ft_defer)
        if ft_defer:
            raise ValueError("H8 returns the complete TP8 sum")
        return self.decode.dispatch_and_reduce(tt_x_tokens, forced_routing, fold)

    def warmup(self):
        if not isinstance(self.decode, DraftExperts):
            super().warmup()

    def view_batch(self, batch_per_device, buffers=None):
        """DraftMoEBlock over the SAME expert weights / gate with batch_per_device = ``batch_per_device`` (own config + scratch buffers; the load-based decode buckets run the drafter for
        the first Ub users of every mesh row: T_d = 5 Ub rows). -> (view, buffers) (``buffers`` shared by the 3 stages of one view).
        """
        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

        from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import clamp_text

        from ..moe_block import load_moe_decode_config

        if isinstance(self.decode, DraftExperts):
            view = copy.copy(self)
            view.decode = self.decode.view(batch_per_device, buffers)
            return view, view.decode.buffers
        md = self.md
        text = clamp_text(CONFIG_PATH.read_text(), "mtp")
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {batch_per_device} ", 1)
        text = text.replace("num_routed_experts: 384", f"num_routed_experts: {N_ROUTED}").replace(
            "select_experts_k: 6", f"select_experts_k: {TOPK}"
        )
        text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
            "  shared_expert_ids_to_devices: fully_replicated\n", ""
        )
        cfg = load_moe_decode_config(text, ttnn.Topology.Linear, md)
        if cfg.mesh_shape != tuple(md.shape):
            cfg = cfg.with_mesh_shape(tuple(md.shape))
        if cfg.batch_per_device != batch_per_device:
            cfg = cfg.model_copy(update={"batch_per_device": batch_per_device})
        if cfg.num_fast_reduce_outputs == 1:
            cfg = cfg.model_copy(
                update={"reduce": cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})}
            )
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
        dec = copy.copy(self.decode)  # shares expert_state, mesh handles, padding flags
        dec.config, dec.buffers = cfg, buffers
        v = copy.copy(self)
        v.decode, v.decode_config = dec, cfg
        return v, buffers


class DraftLayer(_tt.DraftLayer, DSV41Layer):
    def __init__(
        self, md, mesh_config, ccl, attention, norms, mhc_params, moe_weights, users_rows, eps=1e-20, moe_buffers=None
    ):
        self.mesh_device, self.mesh_config, self.ccl = md, mesh_config, ccl
        self.T, self.eps, self.debug = users_rows, eps, None
        self.attention = attention
        _l1v(md, "  layer: start")
        self.mhc_attn = DSV41MHC(md, *mhc_params["attn"])
        self.mhc_ffn = DSV41MHC(md, *mhc_params["ffn"])
        _l1v(md, "  layer: after mhc x2")
        # drafter-scoped mHC switches (the global DSV41_MHC_PRE16 / DSV41_MHC_X2LITE also change the verify layers): fused mixes+collapse+norm front at T_d = 9..16, lite x2 write
        pre_max = int(
            os.environ.get(
                "DSV41_DRAFT_MHC_PRE_MAX", "16" if os.environ.get("DSV41_DRAFT_MHC_PRE16", "0") == "1" else "0"
            )
        )
        if pre_max:
            self.mhc_attn.pre_max = self.mhc_ffn.pre_max = pre_max
        self.x2lite = os.environ.get("DSV41_DRAFT_X2LITE", "0") == "1"
        # DSV41_DRAFT_STREAM_BF16=1 (numerics-changing): the drafter's residual stream is rounded to bf16 after every hc_post (the bf16 reference / GPU model), the verify stream stays fp32
        self.stream_bf16 = os.environ.get("DSV41_DRAFT_STREAM_BF16", "0") == "1"
        self.moe = DraftMoEBlock(md, moe_weights, users_rows, buffers=moe_buffers)
        _l1v(md, "  layer: after moe block ctor")
        self.moe.warmup()
        _l1v(md, "  layer: after moe warmup")
        w0, w1, w2 = moe_weights["shared"]
        self.shared = self.shared_tp = None
        if (
            os.environ.get("DSV41_DRAFT_SHARED_TP", "0") == "1"
            and self.moe.can_fold()
            and os.environ.get("DSV41_DRAFT_SHARED_DT") != "bf16"
        ):  # the column-sharded shared expert of the verify layers (tt/shared_expert_tp.py), folded into the draft MoE's tail: 3 x ~100 us of replicated linears per round -> ~3 x 27 us
            from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP

            self.shared_tp = DSV41SharedExpertColTP(md, w0, w1, w2)
        # The static TP8 fold already supplies the shared branch on every row.
        if self.shared_tp is None or users_rows >= 32:
            dtype = ttnn.bfloat16 if os.environ.get("DSV41_DRAFT_SHARED_DT") == "bf16" else ttnn.bfloat8_b
            self.shared = DSV41SharedExpert(md, w0, w1, w2, dtype=dtype)
        _l1v(md, "  layer: after shared expert")

        def up(t):
            return ttnn.from_torch(
                t.reshape(1, 1, 1, -1).float(),
                device=md,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            )

        self.attn_norm_w, self.ffn_norm_w = up(norms["attn_norm"]), up(norms["ffn_norm"])


class DraftAttention(_tt.DraftAttention, _PagedMixin, DSV41Attention):
    def view_users(self, Ub):
        """Shallow copy for the first Ub users of every mesh row (load-based decode bucket): SAME ring cache (one page per user: the smaller page tables address the pages u < Ub) and weights;
        own T-dependent state (T_d = 5 Ub rows: page tables, block-slot indices, the sharded-memory config of the rows).
        """
        v = copy.copy(self)
        T_d = BLOCK * Ub
        v.T, v.U = T_d, Ub
        # Match the full B8 drafter's inverse rotation in its B4 load bucket.
        full_fuses_inverse_rope = (
            os.environ.get("DSV41_SPEC_FINISH_FUSED_ROPE", "0") == "1"
            and os.environ.get("DSV41_ATTN_POSTFUSE", "0") != "1"
        )
        v._round_inverse_rope_product = self.U == 2 and Ub == 1 and not full_fuses_inverse_rope
        v._ucfg = _ucfg_rows(T_d)
        v.pt = self._mk_pt(torch.arange(Ub).repeat(BLOCK).reshape(T_d, 1))
        v.pt_v = self._mk_pt(torch.arange(Ub).repeat_interleave(self.n).reshape(Ub * self.n, 1))
        blk = []
        for i in range(BLOCK):
            idx = torch.full((T_d,), -1, dtype=torch.int32)
            idx[i * Ub : (i + 1) * Ub] = RING + i
            blk.append(
                ttnn.from_torch(
                    idx.repeat(self.rows),
                    device=self.mesh_device,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        self.mesh_device, dims=(0, None), mesh_shape=(self.rows, self.cols)
                    ),
                )
            )
        v.blk_idx = blk
        return v

    def _rope_inv(self, o, st):
        if getattr(self, "_round_inverse_rope_product", False) and attn_fused.flag("DSV41_ATTN_FUSED_ROPE", "1"):
            attn_fused.rope_inplace_bf16_product(o, st["Ch"], st["nSh"], self.T)
            return ttnn.to_memory_config(o, self._ucfg)
        return super()._rope_inv(o, st)

    def _finish_post(self, o, st):
        """DSV41_DRAFT_POSTFUSE=1: ``_finish`` with the inverse RoPE and the head concat as ONE program (draft_fused.post_concat_tiles)."""
        T = self.T
        c = _DF.post_concat_tiles(o, st["Ch"], st["nSh"], T, NH)
        ttnn.deallocate(o)
        part = self._lin(self._lin(c, self.wo_a, "OA"), self.wo_b, "OB")
        if getattr(
            self, "_ft_defer", False
        ):  # the layer fuses the all-reduce with the mHC post (DSV41_FUSE_TAIL_DRAFT_T=1)
            self._ft_defer = False
            from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

            if _FT.applies(self.mesh_device, T, part):
                return _FT.FusedPartial(part)
        out = self._reduce_output_projection(part)
        return ttnn.reshape(out, (1, 1, T, 5120), (1, 1, 32, 5120))

    def forward(self, x, st):
        if _DF.flag("DSV41_DRAFT_QKPOST") and hasattr(self, "qk_gamma") and self.T <= 32:
            q, kv = self._qkv_post(x, st)
            k = None
        else:
            q, kv, k = self._qkv(x, st)
        if _DF.flag("DSV41_DRAFT_KVW"):
            U = self.U
            _DF.kv_rows_write(
                self.cache, q, self.blk_idx, self.pt, [[i * U + u for i in range(BLOCK)] for u in range(U)]
            )
        else:
            for idx in self.blk_idx:
                ttnn.experimental.paged_update_cache(self.cache, kv, update_idxs_tensor=idx, page_table=self.pt)
        if kv is not None:
            ttnn.deallocate(kv)
        if k is not None:
            ttnn.deallocate(k)
        o = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            self.cache,
            self.cache,
            page_table_tensor=self.pt,
            is_causal=False,
            attn_mask=st["mask"],
            attention_sink=self.sinks,
            scale=self.scale,
            program_config=self._sdpa_cfg(self._k_chunk),
            compute_kernel_config=self.ckc_sdpa,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if (
            _DF.flag("DSV41_DRAFT_POSTFUSE")
            # The stock fused path chooses the rotation by T alone, without the parent bucket's rounding.
            and not getattr(self, "_round_inverse_rope_product", False)
            and self.T <= 32
            and o.layout == ttnn.TILE_LAYOUT
            and not self._skin_on()
            and (not getattr(self, "_ft_defer", False) or _DF.flag("DSV41_FUSE_TAIL_DRAFT_T"))
        ):  # (the skinny wo_a / wo_b and fused-tail branches of the stock _finish keep the stock glue)
            return self._finish_post(o, st)
        return self._finish(o, st)


class DSparkDrafter(_tt.DSparkDrafter):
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
        _l1v(md, "drafter init start")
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
        _l1v(md, "after attn x3")
        self.state = DraftState(md, self.attn[0], U, n, max_pos=max_pos, share_rope=share_rope)
        _l1v(md, "after state")
        self.layers, bufs = [], None
        for a, w in zip(self.attn, stage_w):
            layer = DraftLayer(md, mesh_config, ccl, a, w["norms"], w["mhc"], w["moe"], T_d, moe_buffers=bufs)
            if bufs is None:
                bufs = layer.moe.decode.buffers
            layer.mhc_pool_tag = "mtp"
            self.layers.append(layer)
            _l1v(md, f"after layer {len(self.layers) - 1} init")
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
        if (
            self.main_proj_sh is None
            or self.blocks is None
            or tuple(self.md.shape) != (4, 8)
            or int(hidden.shape[2]) > 32
        ):
            return super()._main_proj(hidden)
        from ..ops.tp8 import gather_draft_taps

        gy, gx = map(int, os.environ.get("DSV41_DRAFT_MP_GRID", "2x10").split("x"))
        part = ttnn.matmul(
            hidden,
            self.main_proj_sh,
            compute_kernel_config=self.ckc,
            core_grid=ttnn.CoreGrid(y=gy, x=gx),
            dtype=ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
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
        if self.verify_ring_j is None or f_next is not None or not self._compact_state():
            return super().write_main_full(hidden, pos, f_next)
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
            return super().draft_full(t_next, f_next)
        if self.blocks is not None and self.blocks.users == self.U and not self.stop:
            tokens, xb = self.blocks.run(self, t_next, f_next)
            result = self._predict(tokens, xb)
        else:
            tokens, state = prepare_rows(self.state, f_next, token=t_next)
            result = self.draft(tokens, None, st=state)
        self.conf_q = self._conf_quant(result["conf"])
        ids = result.get("drafts")
        return result, ids if ids is not None else ttnn.concat(result["tokens"], dim=0)

    def write_main(self, hidden, st_v):
        if self.verify_ring_j is not None:
            # SampleRows derives these indices from Verify's device mask.
            # A zero-filled hidden row must never overwrite a paused user.
            st_v = dict(st_v, ring_j=self.verify_ring_j)
        return super().write_main(hidden, st_v)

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
        if self.stop == "embed":
            return {"tokens": [], "logits": [], "conf": x}
        diag = os.environ.get("DSV41_L1_DIAG") == "1"
        for li, layer in enumerate(self.layers):
            if diag:
                prof = {"_l1_trace": []}
                try:
                    x, pre = layer.forward(x, pre, st, profile=prof)
                finally:
                    for name, alloc, free in prof["_l1_trace"]:
                        print(
                            f"L1DIAG stage {li} after {name:24s} allocated/bank {alloc:8d} largest_free {free:8d}",
                            flush=True,
                        )
            else:
                x, pre = layer.forward(x, pre, st)
            if self.stop == f"stage{li}":
                return {"tokens": [], "logits": [], "conf": x}
        if self.stop == "stages":
            return {"tokens": [], "logits": [], "conf": x}
        R = (
            Tp or T
        )  # rows carried to the end (the pad rows are independent of the real ones; every consumer takes the first T rows)
        if os.environ.get("DSV41_DRAFT_HEAD_COLLAPSE", "0") == "1" and R <= 32:
            # hc_pre collapse + bf16 rounding in the mHC collapse program (same maths as the matmul below; no [R,1,1,D] -> [1,1,R,D] retile)
            from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import mhc_collapse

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
        if self.projection is not None and self.projection.rows == R and rm_mode and self.stop != "head":
            lrm = self.projection.run(xn)
        elif rm_mode and self.stop != "head" and os.environ.get("DSV41_XMM_DRAFT_HEAD", "0") == "1":
            # DSV41_XMM_DRAFT_HEAD=1 (default off, bit-identical): the exact skinny matmul writes the row-major logits directly (no to_layout)
            lrm = _DF.xmm_matmul("draft_head", xn, hw_d, ckc_d, ttnn.float32, out_rm=True)
        if lrm is not None:
            logits = lrm
        else:
            logits = ttnn.matmul(xn, hw_d, compute_kernel_config=ckc_d, dtype=ttnn.float32)  # [1,1,R,V/cols]
        if self.stop == "head":
            return {"tokens": [], "logits": [], "conf": logits}
        return select_proposals(self, tok_rows, xb, logits, row_major=rm_mode)
