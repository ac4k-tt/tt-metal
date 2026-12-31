# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""AC4K MTP attention, gates, experts and stage views over the model weights."""

import copy
import os

import torch

import ttnn

from ..attention import DSV41Attention
from ..galaxy_topology import ep4_etp8_enabled
from ..layer import DSV41Layer
from ..ops import attn_fused
from ..ops.moe.draft import DraftExperts
from ..ops.moe.ep4_routing import build_ep4_expert_state
from ..spec_attention import _PagedMixin
from ..upstream.flash.tt import draft_fused as _DF
from ..upstream.flash.tt import fzd as _FZD
from ..upstream.flash.tt.attention import HEAD_DIM, NH, PAD_HEADS, WINDOW
from ..upstream.flash.tt.mhc import DSV41MHC
from ..upstream.flash.tt.moe_block import CONFIG_PATH
from ..upstream.flash.tt.router import ROUTED_GAIN
from ..upstream.flash.tt.shared_expert_v2 import (
    DSV41SharedExpertV2 as DSV41SharedExpert,
)
from . import BLOCK, L_D, N_ROUTED, RING, TOPK


class DraftGate:
    """Exact fp32 router (``DSV41Gate._forward_exact_fast2`` maths) for 128 experts, top-3: no bf16 kernel path, no bias shift needed."""

    def __init__(self, md, gate_weight, gate_bias, k=TOPK, scale=1.5):
        E = gate_bias.numel()
        self.k, self.E, self.scale = k, E, scale
        rep = ttnn.ReplicateTensorToMesh(md)
        c = lambda t, dt=ttnn.float32: ttnn.from_torch(
            t, device=md, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )
        self._w = c(gate_weight.to(torch.bfloat16).reshape(1, 1, -1, E), ttnn.bfloat16)
        self._bias = c(gate_bias.reshape(1, 1, 1, E))
        self._zero = c(torch.zeros(1, 1, 1, E))
        self._arange = c(torch.arange(E, dtype=torch.float32).reshape(1, 1, 1, E))
        self._arange_col = c(torch.arange(E, dtype=torch.float32).reshape(1, 1, E, 1))
        self._ones_k = c(torch.ones(1, 1, k, k))
        self.ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def idle_arg(self):
        """DSV41_RFL_IDLEMASK_D=1 (call time, default off): (pos_v, U, n, T_d) set by the drafter around its stages (``_idle_d``) for the
        idle-row remap of router_select; None when off or not set"""
        if os.environ.get("DSV41_RFL_IDLEMASK_D", "0") != "1":
            return None
        return getattr(self, "_idle_d", None)

    def forward(self, tt_x):
        T, k = tt_x.shape[2], self.k
        mc = ttnn.L1_MEMORY_CONFIG
        U, UT = ttnn.UnaryWithParam, ttnn.UnaryOpType
        acts = [U(UT.SOFTPLUS, 1.0, 20.0), U(UT.SQRT)]
        logits = None
        if _DF.flag("DSV41_XMM_GATE"):
            # (default off, bit-identical: HiFi4 / fp32 / no L1 acc is the spill path, the same fp32 sum for any K blocking; see draft_fused.xmm_spill)
            logits = _DF.xmm_spill("draft_gate", tt_x, self._w, self.ckc, ttnn.float32, memory_config=mc)
        if logits is None:
            logits = ttnn.matmul(
                tt_x,
                self._w,
                compute_kernel_config=self.ckc,
                dtype=ttnn.float32,
                core_grid=ttnn.CoreGrid(y=1, x=4),
                memory_config=mc,
            )
        if _DF.flag("DSV41_DRAFT_ROUTER_PRE") and _DF.router_pre_ok(logits, self._zero, self._bias):
            score, rank = _DF.router_pre(
                logits, self._zero, self._bias, beta=1.0, threshold=20.0
            )  # the two adds below as one program
            ttnn.deallocate(logits)
        else:
            score = ttnn.add(logits, self._zero, input_tensor_a_activations=acts, memory_config=mc)
            ttnn.deallocate(logits)
            rank = ttnn.add(score, self._bias, memory_config=mc)
        if os.environ.get("DSV41_DRAFT_ROUTER", "fused") == "fused":
            # ONE JIT program (one scalar core per token row) = topk + one-hot select + normalise + layout chain (~13 ops), same maths as DSV41Gate._forward_fused
            from ..upstream.flash.tt.router_select import router_select

            w, idx = router_select(rank, score, k, 1e-20, self.scale / ROUTED_GAIN, idle=self.idle_arg())
            ttnn.deallocate(rank)
            ttnn.deallocate(score)
            return w, idx
        _, idx = ttnn.topk(rank, k=k, dim=-1, largest=True, sorted=True, memory_config=mc)
        ttnn.deallocate(rank)
        idxf = ttnn.typecast(idx, ttnn.float32, memory_config=mc)
        div_kw = dict(
            input_tensor_b_activations=[U(UT.ADD_UNARY_SFPU, 1e-20)],
            activations=[U(UT.MUL_UNARY_SFPU, self.scale / ROUTED_GAIN)],
            dtype=ttnn.bfloat16,
            memory_config=mc,
        )
        onehot = ttnn.eq(
            ttnn.permute(idxf, (0, 3, 2, 1), memory_config=mc), self._arange, memory_config=mc
        )  # [1,k,T,E]
        sel = ttnn.sum(
            ttnn.multiply(onehot, score, memory_config=mc), dim=-1, keepdim=True, memory_config=mc
        )  # [1,k,T,1]
        den = ttnn.sum(sel, dim=1, keepdim=True, memory_config=mc)
        w = ttnn.permute(ttnn.div(sel, den, **div_kw), (0, 3, 2, 1), memory_config=mc)  # [1,1,T,k]
        weights = ttnn.view(
            ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG), (T, 1, 1, k)
        )
        indices = ttnn.view(
            ttnn.to_layout(
                ttnn.typecast(idx, ttnn.uint16, memory_config=mc),
                ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            (T, 1, 1, k),
        )
        return weights, indices


def _ucfg_rows(T):
    return ttnn.create_sharded_memory_config(
        shape=(PAD_HEADS, HEAD_DIM),
        core_grid=ttnn.num_cores_to_corerangeset(T, ttnn.CoreCoord(8, 8), row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


class DraftMoEBlock:
    def __init__(self, md, weights, batch_per_device, topology=ttnn.Topology.Linear, buffers=None):
        from ..moe_block import DSV41MoEBlock, DSV41MoEDecode, load_moe_decode_config
        from ..upstream.flash.tt.moe_block import clamp_text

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
        if forced_routing is not None and isinstance(self.decode, DraftExperts):
            if ft_defer:
                raise ValueError("H8 returns the complete TP8 sum")
            return self.decode.dispatch_and_reduce(tt_x_tokens, forced_routing, fold)
        pre = self.__dict__.pop("_fzd_wi", None)  # (DSV41_FZD_FFN: the router already ran beside the shared expert)
        w, idx = pre if pre is not None else self.gate.forward(tt_x_gate)
        if idx.dtype != ttnn.uint16:
            idx = ttnn.typecast(idx, ttnn.uint16)
        if idx.layout != ttnn.ROW_MAJOR_LAYOUT:
            idx = ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT)
        if w.dtype != ttnn.bfloat16:
            w = ttnn.typecast(w, ttnn.bfloat16)
        if w.layout != ttnn.ROW_MAJOR_LAYOUT:
            w = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
        if (
            fold is not None
        ):  # DSV41_DRAFT_SHARED_TP=1: this column's partial of the shared expert, added to the routed partial before the reduce_scatter
            self.decode.fold = fold
        if ft_defer:
            self.decode.ft_defer = True
        try:
            return self.decode.forward(tt_x=tt_x_tokens, tt_scores=w, tt_indices=idx, layer_id=0)
        finally:
            if fold is not None:
                self.decode.fold = None
            if ft_defer:
                self.decode.ft_defer = False

    def warmup(self):
        """Same L1 steering as ``DSV41MoEBlock.warmup`` (hole under the persistent allocations before the program's first compile)."""
        if isinstance(self.decode, DraftExperts):
            return
        md = self.md
        nb = ttnn.get_memory_view(md, ttnn.BufferType.L1).num_banks
        tile_row = lambda n: ttnn.empty(
            [1, 1, 32, 32 * nb * n],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        hole, fence = (
            tile_row(int(os.environ.get("DSV41_HOLE_TILES", "16"))),
            tile_row(2),
        )  # hole >> the small L1 outputs of moe_compute (they eat a 2 KB hole before the semaphore is created)
        ttnn.deallocate(hole)
        T, H = self.decode_config.batch_per_device, self.decode_config.hidden_size
        zeros = lambda shape, lay: ttnn.from_torch(
            torch.zeros(shape),
            device=md,
            dtype=ttnn.bfloat16,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        xg, xt = zeros([1, 1, T, H], ttnn.TILE_LAYOUT), zeros([T, 1, 1, H], ttnn.ROW_MAJOR_LAYOUT)
        gw, gi = self.gate.forward(xg)
        out = self.decode.forward(
            tt_x=xt,
            tt_scores=gw if gw.dtype == ttnn.bfloat16 else ttnn.typecast(gw, ttnn.bfloat16),
            tt_indices=gi,
            layer_id=0,
        )
        ttnn.synchronize_device(md)
        ttnn.deallocate(out)
        ttnn.deallocate(fence)

    def can_fold(self):
        """True when ``forward(..., fold=partial)`` is supported (fused tail path, DSV41_DRAFT_MOE_TAIL=1)."""
        return hasattr(self.decode, "tail_ok") and self.decode.tail_ok()

    @property
    def supports_ft_defer(self):
        """DSV41_FUSE_TAIL_DRAFT_T=1: forward(..., ft_defer=True) may return a FusedPartial (the drafter's MoE tail joins the fused all-reduce)."""
        return _DF.flag("DSV41_FUSE_TAIL_DRAFT_T")

    def view_batch(self, batch_per_device, buffers=None):
        """DraftMoEBlock over the SAME expert weights / gate with batch_per_device = ``batch_per_device`` (own config + scratch buffers; the load-based decode buckets run the drafter for
        the first Ub users of every mesh row: T_d = 5 Ub rows). -> (view, buffers) (``buffers`` shared by the 3 stages of one view).
        """
        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

        from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers

        from ..moe_block import load_moe_decode_config
        from ..upstream.flash.tt.moe_block import clamp_text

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


class DraftLayer(DSV41Layer):
    def __init__(
        self, md, mesh_config, ccl, attention, norms, mhc_params, moe_weights, users_rows, eps=1e-20, moe_buffers=None
    ):
        self.mesh_device, self.mesh_config, self.ccl = md, mesh_config, ccl
        self.T, self.eps, self.debug = users_rows, eps, None
        self.attention = attention
        self.mhc_attn = DSV41MHC(md, *mhc_params["attn"])
        self.mhc_ffn = DSV41MHC(md, *mhc_params["ffn"])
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
        self.moe.warmup()
        w0, w1, w2 = moe_weights["shared"]
        self.shared = self.shared_tp = None
        if (
            os.environ.get("DSV41_DRAFT_SHARED_TP", "0") == "1"
            and self.moe.can_fold()
            and os.environ.get("DSV41_DRAFT_SHARED_DT") != "bf16"
        ):  # the column-sharded shared expert of the verify layers (tt/shared_expert_tp.py), folded into the draft MoE's tail: 3 x ~100 us of replicated linears per round -> ~3 x 27 us
            from ..upstream.flash.tt.shared_expert_tp import DSV41SharedExpertColTP

            self.shared_tp = DSV41SharedExpertColTP(md, w0, w1, w2)
        # The static TP8 fold already supplies the shared branch on every row.
        if self.shared_tp is None or users_rows >= 32:
            dtype = ttnn.bfloat16 if os.environ.get("DSV41_DRAFT_SHARED_DT") == "bf16" else ttnn.bfloat8_b
            self.shared = DSV41SharedExpert(md, w0, w1, w2, dtype=dtype)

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

    def forward(self, *args, **kwargs):
        with _FZD.stage():
            return super().forward(*args, **kwargs)

    def fzd_ffn_front(self, h):
        """DSV41_FZD_FFN: the shared-expert partial, with the router's (w, idx) left for this stage's MoE forward; None = stock path"""
        r = _FZD.ffn_front(self.shared_tp, self.moe, h)
        if r is None:
            return None
        part, self.moe._fzd_wi = r
        return part

    def view_users(self, attention_view, moe_view, T_d):
        """The same stage (weights, mHC, shared expert) for T_d = 5 Ub draft rows: its own attention view and MoE view (batch T_d)."""
        v = copy.copy(self)
        v.T, v.attention, v.moe = T_d, attention_view, moe_view
        return v


class DraftAttention(_PagedMixin, DSV41Attention):
    def __init__(self, md, mesh_config, ccl, w, freqs_cis, users_per_row, n):
        T_d = BLOCK * users_per_row
        super().__init__(md, mesh_config, ccl, w, freqs_cis, users_per_row=T_d, max_seq=32)
        self.U, self.n = users_per_row, n
        self.page, self.ppu = L_D, 1
        U = users_per_row
        mk = lambda per_dev: ttnn.from_torch(
            per_dev.repeat(self.rows, 1).to(torch.int32),
            device=md,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )
        self.pt = mk(torch.arange(U).repeat(BLOCK).reshape(T_d, 1))  # draft rows i*U+u -> page u
        self._mk_pt = mk
        self.pt_v = mk(torch.arange(U).repeat_interleave(n).reshape(U * n, 1))  # verify rows u*n+j -> page u
        self.cache = self._up(torch.zeros(U, 1, L_D, HEAD_DIM))
        # row-masked block-slot indices: call i writes the rows of block index i (rows i*U .. i*U+U-1) at slot RING + i
        blk = []
        for i in range(BLOCK):
            idx = torch.full((T_d,), -1, dtype=torch.int32)
            idx[i * U : (i + 1) * U] = RING + i
            blk.append(
                ttnn.from_torch(
                    idx.repeat(self.rows),
                    device=md,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
                )
            )
        self.blk_idx = blk
        self._k_chunk = 64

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
            from ..upstream.flash.tt import fuse_tail_ar as _FT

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

    def view_n(self, n):
        """Shallow copy for another verify block size n: SAME ring cache / weights, own verify-row page table."""
        v = copy.copy(self)
        v.n = n
        v.pt_v = self._mk_pt(torch.arange(self.U).repeat_interleave(n).reshape(self.U * n, 1))
        return v

    def seed_ring(self, ring, S):
        """ring [rows*U, 128, 512] reference window cache (slot = pos % 128) after S prefilled positions -> paged cache slots pos % RING."""
        full = torch.zeros(ring.shape[0], L_D, HEAD_DIM)
        for y in range(max(0, S - WINDOW), S):
            full[:, y % RING] = ring[:, y % WINDOW]
        self._seed_cache(full)

    def write_main_rows(self, kv_rows, idx_j):
        """kv_rows [1,T_v,32,512] L1 sharded (row 0 = RoPE'd main_kv of verify row t); idx_j: per block index j an int32 [T_v] slot tensor (-1 = skip)."""
        for idx in idx_j:
            ttnn.experimental.paged_update_cache(self.cache, kv_rows, update_idxs_tensor=idx, page_table=self.pt_v)

    def _qkv_post(self, x, st):
        """DSV41_DRAFT_QKPOST=1: ``_qkv`` with the slice + q / kv rms_norm as ``qk_norm`` and concat + create_heads + RoPE as ``qk_heads``
        (both bit-equal to the op chains they replace) -> (q_rot [1,T,9,512] DRAM, the same rows L1 height-sharded for the cache writes).
        """
        from ..upstream.flash.tt.attn_pre import qk_heads
        from ..upstream.flash.tt.qk_norm import qk_norm

        T = self.T
        y = self._lin(x, self.wqkv, "QKV")
        qr, kvn = qk_norm(y, self.qk_gamma, T, self.eps)
        ttnn.deallocate(y)
        q = self._lin(qr, self.wq_b, "QB")
        ttnn.deallocate(qr)
        q_rot = qk_heads(kvn, q, st["Ch"], st["Sh"], T)
        ttnn.deallocate(kvn)
        ttnn.deallocate(q)
        return q_rot, (None if _DF.flag("DSV41_DRAFT_KVW") else ttnn.to_memory_config(q_rot, self._ucfg))
