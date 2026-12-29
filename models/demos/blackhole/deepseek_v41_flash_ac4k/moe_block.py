# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import ttnn
from models.common.moe.tt_moe_decode import TTMoEDecode
from models.common.moe.tt_moe_decode_config import TTMoEDecodeConfig
from models.common.moe.tt_moe_gate_config import TTMoEGateConfig
from models.demos.blackhole.deepseek_v41_flash.tt import layer_fmt
from models.demos.blackhole.deepseek_v41_flash.tt import moe_block as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import (
    CONFIG_PATH,
    ROUTE_LOG,
    ROUTE_ON,
    _read_rows,
    clamp_text,
)
from models.demos.blackhole.deepseek_v41_flash.tt.router import DSV41Gate

from .config import profile
from .galaxy_topology import (
    ep4_etp8_enabled,
    routed_num_links,
    try_recursive_halving,
)
from .moe_weights import load_router_weights, prefill_gate
from .ops.moe.ep4_routing import build_ep4_expert_state

_RS_CCL = [None]  # the CCLManager of the model (set by Layer): DSV41_MOE_RS_MIN=1 takes the lean semaphores from it


def set_rs_ccl(ccl):
    _RS_CCL[0] = ccl


class DSV41MoEDecode(TTMoEDecode):
    def forward(self, tt_x, tt_scores, tt_indices, layer_id=0):
        cfg = self.config
        (x, dx), (ids, di), (scores, ds) = self._format_dispatch_inputs(tt_x, tt_indices, tt_scores)
        mapping = self.expert_state.tt_expert_mapping
        dispatched = self._dispatch(x, ids, scores, mapping, cfg.dispatch.model_dump())
        if dx:
            ttnn.deallocate(x)
        if ds:
            ttnn.deallocate(scores)
        slots = self._compute_experts(*dispatched, mapping, layer_id)
        # Two-row TP always uses one partial per lane and a single TP8 reduction.
        unsqueezed = ttnn.unsqueeze(slots, dim=1)
        if cfg.use_post_combine_tilize:
            tiled = ttnn.experimental.deepseek_moe_post_combine_tilize(
                unsqueezed, **cfg.post_combine_tilize.model_dump()
            )
        else:
            tiled = ttnn.tilize_with_val_padding(
                unsqueezed,
                output_tensor_shape=[int(slots.shape[0]), 1, ttnn.TILE_SIZE, cfg.hidden_size],
                pad_value=0.0,
                **cfg.tilize_with_val_padding.model_dump(),
            )
        (partial,) = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
            tiled, ids, mapping, scores_tensor=tt_scores, **cfg.reduce.model_dump()
        )
        ttnn.deallocate(tiled)
        if di:
            ttnn.deallocate(ids)
        output = self._reduce_scatter(partial)
        ttnn.deallocate(partial)
        return output

    def _dispatch(self, x, ids, scores, mapping, options):
        from .ops.moe.decode import dispatch

        return dispatch(
            x, ids, scores, mapping, self.buffers,
            axis=self.config.cluster_axis, links=options["num_links"], draft_slots=getattr(self, "draft_slots", None),
        )

    def _compute_experts(self, sparse, ids, scores, mapping, layer_id):
        from .ops.moe.decode_experts import compute

        return compute(
            self.buffers,
            mapping,
            self.expert_state.tt_w0_w1,
            self.expert_state.tt_w2,
            layer_id,
            self._compute_kwargs(),
            ep4=ep4_etp8_enabled(),
            links=self.config.dispatch.num_links,
        )

    def _reduce_scatter(self, tensor, *, lean_ccl=None):
        cfg = self.config.reduce_scatter
        if cfg.dim in (-1, 3) and cfg.cluster_axis == 1:
            output = try_recursive_halving(
                self._mesh,
                "moe",
                tensor,
                self.config.batch_per_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if lean_ccl is not None else cfg.memory_config,
            )
            if output is not None:
                return output
        if lean_ccl is not None:
            from models.demos.blackhole.deepseek_v41_flash.tt import ccl_lean

            return ccl_lean.reduce_scatter_lean(tensor, lean_ccl, cluster_axis=cfg.cluster_axis)
        return ttnn.reduce_scatter(tensor, **cfg.model_dump())


class _TailDecode(DSV41MoEDecode):
    """TTMoEDecode whose tilize + fast_reduce tail is one fused program (moe_tail.py) when T < 32; set DSV41_MOE_TAIL=0 for the stock path."""

    def tail_ok(self):
        cfg = self.config
        return not (
            os.environ.get("DSV41_MOE_TAIL", "1") == "0"
            or cfg.batch_per_device >= ttnn.TILE_SIZE
            or cfg.num_fast_reduce_outputs != 1
            or self._needs_fast_reduce_padding
            or cfg.num_shared_experts != 0
        )

    fold = None  # DSV41_SHARED_EXPERT_TP=1: [1,1,T,D] bf16 partial of the column-sharded shared expert, added to the routed partial before the reduce_scatter
    ft_defer = False  # DSV41_FUSE_TAIL: return the un-reduced partial (FusedPartial) instead of the reduce_scatter result; the layer fuses RS + AG + mHC post (tt/fuse_tail_ar.py)

    def forward(self, tt_x, tt_scores, tt_indices, layer_id: int = 0):
        pass

        cfg = self.config
        rcl = getattr(self.expert_state, "rc_layer", None)  # DSV41_MOE_RC (tt/moe_rc.py): in-column replicas installed
        if rcl is not None and os.environ.get("DSV41_MOE_RC_ACTIVE", "1") == "0":
            # call time: the stock dispatch and no choice op over the installed 12 + R slots (A/B arms without the replicas)
            rcl = None
        if not self.tail_ok():
            if rcl is not None:
                raise RuntimeError("DSV41_MOE_RC needs the fused tail path (T < 32, DSV41_MOE_TAIL != 0)")
            if self.fold is not None:
                raise RuntimeError("shared-expert fold needs the fused tail path (T < 32, DSV41_MOE_TAIL != 0)")
            return super().forward(tt_x, tt_scores, tt_indices, layer_id)
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor

        from .ops.moe.moe_tail import moe_tail

        if not hasattr(self, "_col"):
            self._col = make_col_tensor(self._mesh)
        (x_t, d_x), (i_t, d_i), (s_t, d_s) = self._format_dispatch_inputs(tt_x, tt_indices, tt_scores)
        disp = cfg.dispatch.model_dump()
        disp_map = self.expert_state.tt_expert_mapping
        if rcl is not None:  # the copy is chosen after the dispatch: every chip that may run it gets the token
            disp_map = getattr(self.expert_state, "rc_disp_map", None)  # home + replica chips (tt/moe_rc.py)
            if disp_map is None:
                disp_map = self.expert_state.tt_expert_mapping
                disp["dispatch_algorithm"] = ttnn.DispatchAlgorithm.BROADCAST
            else:  # the only writer that reads the 0x5RCC entries
                disp["dispatch_algorithm"] = ttnn.DispatchAlgorithm.SPARSE_MCAST_SHORTEST_PATH
        sparse, o_idx, o_sc = self._dispatch(x_t, i_t, s_t, disp_map, disp)
        cmp_map = self.expert_state.tt_expert_mapping
        if rcl is not None:
            # the tilize cores choose (the mapping's extra page is the choice table), or the rc_choice op renames ids
            cmp_map = getattr(self.expert_state, "rc_cmp_map", None)
            if cmp_map is None:
                from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

                moe_rc.rc_choice(o_idx, moe_rc.tables(self._mesh), rcl)
                cmp_map = self.expert_state.tt_expert_mapping
        if d_x:
            ttnn.deallocate(x_t)
        if d_s:
            ttnn.deallocate(s_t)
        combine = self._compute_experts(sparse, o_idx, o_sc, cmp_map, layer_id)
        fold_in_tail = (
            self.fold is not None
            and os.environ.get("DSV41_TAIL_FOLD", "0")
            == "1"  # call-time arm: the fold add inside the tail kernel (one op less)
            and self.fold.dtype == ttnn.bfloat16
            and self.fold.layout == ttnn.TILE_LAYOUT
        )
        red = moe_tail(
            combine,
            tt_scores,
            tt_indices,
            self.expert_state.tt_expert_mapping,
            self._col,
            fold=self.fold if fold_in_tail else None,
            expert_shards_in_every_column=ep4_etp8_enabled(),
        )
        if d_i:
            ttnn.deallocate(i_t)
        if self.fold is not None and not fold_in_tail:
            red2 = ttnn.add(red, self.fold, dtype=ttnn.bfloat16)
            ttnn.deallocate(red)
            red = red2
        from models.demos.blackhole.deepseek_v41_flash.tt import ccl_lean

        if self.ft_defer:
            self.ft_defer = False
            from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

            if _FT.applies(self._mesh, int(red.shape[2]), red):
                return _FT.FusedPartial(red)

        out = self._reduce_scatter(red, lean_ccl=_RS_CCL[0] if ccl_lean.moe_rs_min_enabled() else None)
        ttnn.deallocate(red)
        return out


def load_moe_decode_config(text, topology, mesh_device):
    """Use endpoint-addressed dispatch/combine over the physical 2D fabric for paired TP rows."""
    cfg = TTMoEDecodeConfig.from_yaml(text, topology=ttnn.Topology.Linear)
    dp_links = routed_num_links(mesh_device, axis=0)
    tp_links = routed_num_links(mesh_device, axis=1)
    compute = cfg.compute
    if ep4_etp8_enabled():
        compute = compute.model_copy(update={"intermediate_size": compute.intermediate_size // mesh_device.shape[1]})
    return cfg.model_copy(
        update={
            "dispatch": cfg.dispatch.model_copy(
                update={"dispatch_algorithm": ttnn.DispatchAlgorithm.SPARSE_UNICAST, "num_links": dp_links}
            ),
            "compute": compute,
            "reduce_scatter": cfg.reduce_scatter.model_copy(update={"num_links": tp_links}),
        }
    )


class DSV41MoEBlock(_tt.DSV41MoEBlock):
    @layer_fmt.ctor_ctx  # DSV41_BFP4_LAYERS / _MAX_LAYER: the expert weights of this block are packed / uploaded in the layer's own format
    def __init__(
        self,
        mesh_device,
        weights: dict,
        topology=ttnn.Topology.Linear,
        batch_per_device: int = 4,
        gate_bias_shift=0.0,
        shared_in_moe: bool = False,
        buffers=None,
        expert_state=None,
    ):
        """``shared_in_moe=False`` (default) leaves the shared expert out of ``moe_compute`` (bfp4-only) -- the layer
        adds it separately in higher precision, see shared_expert.py. ``expert_state``: the already uploaded routed-expert weights of this layer
        (``_TTMoEDecodeExpertState`` of an earlier block, batch independent): they are reused instead of read from the cache again (Model.reconfigure).
        """
        self._topology, self._shared_in_moe = topology, shared_in_moe
        decode_cfg, gate_cfg = self._configs(mesh_device, batch_per_device, topology, shared_in_moe)
        if (
            weights.get("expert_mapping") is not None
        ):  # DSV41_MOE_PLACE (tt/moe_place.py): this layer's experts sit on the chips of the permutation
            decode_cfg = decode_cfg.model_copy(
                update={
                    "experts": decode_cfg.experts.model_copy(update={"expert_mapping": list(weights["expert_mapping"])})
                }
            )

        self.mesh_device = mesh_device
        self.decode_config = decode_cfg

        def standard_gate():
            return DSV41Gate(
                mesh_device,
                gate_cfg,
                torch_gate_weight=weights["gate_weight"],
                torch_gate_bias=weights["gate_bias"],
                bias_shift=gate_bias_shift,
                torch_gate_bias_vl=weights.get("gate_bias_vl"),
            )

        # Keep the non-adaptive construction order. The adaptive graph
        # binds its gate once the resident EP4 format is known.
        adaptive = profile().adaptive_prefill
        if not adaptive:
            self.gate = standard_gate()
        self._verify_layer = None
        self._partial_gate = None
        self._partial_op = None
        self._partial_layer_id = weights.get("layer_id", 0)
        if expert_state is not None:
            self._bind_expert_state(weights, expert_state, buffers)
        elif __import__("os").environ.get("DSV41_UNI_NODECODE") == "1":
            # PREFILL-ONLY measurement mode (DSV41_PREFILL_MOE=unified): no moe_compute expert weights on the device (DRAM would not fit them next to the
            # unified-layout copy); decode through this block is not possible. Scratch buffers / config as TTMoEDecode.__init__ builds them.
            self.decode = self._weightless_decode(mesh_device, decode_cfg, buffers)
        else:
            self._build_decode(mesh_device, decode_cfg, weights, shared_in_moe, buffers)
        if adaptive:
            self.gate = (
                prefill_gate(mesh_device, gate_cfg, weights, gate_bias_shift, self._partial_gate)
                if self._partial_gate is not None
                else standard_gate()
            )
        self.decode._mesh = mesh_device

    @staticmethod
    def _configs(mesh_device, batch_per_device, topology, shared_in_moe):
        """(decode config, gate config) for ``batch_per_device`` tokens per device."""
        text = CONFIG_PATH.read_text()
        # the derived memory configs (dispatch input shards, ...) are computed from batch_per_device when the config is parsed,
        # so the batch size has to be in the YAML text itself (updating the field afterwards leaves them sized for 4 users)
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {batch_per_device} ", 1)
        text = clamp_text(text, "decode")
        if not shared_in_moe:
            text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
                "  shared_expert_ids_to_devices: fully_replicated\n", ""
            )
        mesh_shape = tuple(mesh_device.shape)
        decode_cfg = load_moe_decode_config(text, topology, mesh_device)
        if decode_cfg.mesh_shape != mesh_shape:
            decode_cfg = decode_cfg.with_mesh_shape(mesh_shape)
        if decode_cfg.batch_per_device != batch_per_device:
            decode_cfg = decode_cfg.model_copy(update={"batch_per_device": batch_per_device})
        if decode_cfg.num_fast_reduce_outputs == 1:
            # Generic ttnn.reduce_scatter path (non-Ring topology): its CCL address generator rejects the
            # ND_SHARDED L1 default of the fast-reduce output, so hand it interleaved DRAM instead.
            decode_cfg = decode_cfg.model_copy(
                update={
                    "reduce": decode_cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})
                }
            )
        gate_cfg = TTMoEGateConfig.from_yaml(text).model_copy(update={"batch_per_device": batch_per_device})
        return decode_cfg, gate_cfg

    def for_batch(self, batch_per_device, buffers=None):
        """A block for ANOTHER number of tokens per device (a decode bucket, tt/decode_buckets.py) that shares everything batch independent with this one (routed-expert weights, the
        router: its exact path reads the token count from its input) and owns the decode scratch buffers / config of the new size (``buffers``: those of an earlier block of the
        same bucket). The expert-weight state of this block is reused."""
        import copy

        nb = copy.copy(self)
        decode_cfg, _ = self._configs(self.mesh_device, batch_per_device, self._topology, self._shared_in_moe)
        nb.decode_config = decode_cfg
        nb._partial_op = None
        nb.decode = nb._decode_view(self.decode.expert_state, buffers)
        nb.decode._mesh = self.mesh_device
        return nb

    @staticmethod
    def _weightless_decode(mesh_device, cfg, buffers, expert_state=None, decode_class=_TailDecode):
        from types import SimpleNamespace

        from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers
        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

        dec = object.__new__(decode_class)
        dec.config = cfg
        dec.expert_state = (
            expert_state
            if expert_state is not None
            else SimpleNamespace(tt_expert_mapping=None, tt_w0_w1=None, tt_w2=None)
        )
        if buffers is None:
            bd = cfg.buffers.model_dump()
            bd["compute_tilize_drain_core"] = ttnn.experimental.get_moe_tilize_drain_core(
                mesh_device,
                cfg.compute.output_height_shard_dim,
                auto_output_width_shard_dim(cfg.hidden_size),
                cfg.hidden_size,
                mux_core_range_set=cfg.compute.mux_core_range_set,
            )
            buffers = _TTMoEDecodeBuffers(mesh_device, **bd)
        dec.buffers = buffers
        return dec

    def _decode_view(self, expert_state, buffers):
        # Model and bucket builders share the first non-None decode.buffers across layers.
        # The fixed 12-row workspace is private to MoEVerify, even in a mixed-precision model.
        if self._verify_layer is not None:
            from types import SimpleNamespace

            # Reserve retained outputs before warmup and trace capture, also for shallow batch views.
            self.__dict__.pop("last_routing", None)
            self._verify_routes = (
                None
                if os.environ.get("DSV41_DROP_LAST_ROUTING") == "1"
                else self._verify_layer.allocate_routes(self.decode_config.batch_per_device)
            )
            return SimpleNamespace(config=self.decode_config, expert_state=expert_state, buffers=None)
        return self._weightless_decode(self.mesh_device, self.decode_config, buffers, expert_state=expert_state)

    def _bind_expert_state(self, weights, expert_state, buffers):
        splitk_fn = getattr(expert_state, "splitk_weights", None)
        if ep4_etp8_enabled() and not self._shared_in_moe and callable(splitk_fn):
            sp_weights = splitk_fn(self._partial_layer_id)
            if len(sp_weights) == 3 and sp_weights[2] == "down4":
                if float(os.environ.get("DSV41_ROUTED_GAIN", "1")) != 1:
                    raise ValueError("the native EP4 x ETP8 router uses the checkpoint score scaling factor")
                from .ops.moe.moe_verify import MoEVerifyLayer

                self._partial_gate = load_router_weights(self.mesh_device, weights)
                self._verify_layer = MoEVerifyLayer(
                    self.mesh_device,
                    *self._partial_gate,
                    *sp_weights[:2],
                    paired=os.environ.get("DSV41_AC4K_VERIFY") == "1" and self.decode_config.batch_per_device == 4,
                )
                self.supports_ft_defer = False
        self.decode = self._decode_view(expert_state, buffers)

    def _build_decode(self, mesh_device, decode_cfg, weights, shared_in_moe, buffers):
        if ep4_etp8_enabled():
            if shared_in_moe or weights.get("expert_mapping") is not None:
                raise ValueError("EP4 requires the separate shared expert and contiguous routed expert placement")
            state = build_ep4_expert_state(mesh_device, weights, decode_cfg.experts.num_routed_experts)
            self._bind_expert_state(weights, state, buffers)
            return
        self.decode = _TailDecode(
            mesh_device=mesh_device,
            config=decode_cfg,
            torch_w0=weights["w0"],
            torch_w1=weights["w1"],
            torch_w2=weights["w2"],
            shared_id_to_torch_w0=weights["shared_w0"] if shared_in_moe else None,
            shared_id_to_torch_w1=weights["shared_w1"] if shared_in_moe else None,
            shared_id_to_torch_w2=weights["shared_w2"] if shared_in_moe else None,
            weight_cache_dir=weights.get("cache_dir"),
            buffers=buffers,
        )

    def can_fold(self):
        """True when ``forward(..., fold=partial)`` is supported (fused tail or EP4 x ETP8 MoEVerify path)."""
        if self._verify_layer is not None:
            return True
        return hasattr(self.decode, "tail_ok") and self.decode.tail_ok()

    def forward_partial(self, x, shared):
        """Return this lane's 12-row BF16 DRAM partial before ETP reduction."""
        if self._partial_gate is None or self.decode_config.batch_per_device != 12:
            raise ValueError("enable native EP4 split-K with 12 source rows to produce the partial")
        if self._partial_op is None:
            from .ops.moe.moe_partial import MoEPartial

            weights = self.decode.expert_state.splitk_weights(self._partial_layer_id)
            self._partial_op = MoEPartial(
                *self._partial_gate,
                *weights[:2],
                down4=len(weights) == 3 and weights[2] == "down4",
                buffers=self._verify_layer.ws.routed.buffers,
                mapping=self.decode.expert_state.tt_expert_mapping,
            )
        return self._partial_op.forward_partial(x, shared)

    def forward(
        self, tt_x_gate: ttnn.Tensor, tt_x_tokens: ttnn.Tensor, forced_routing=None, fold=None, ft_defer=False
    ) -> ttnn.Tensor:
        """tt_x_gate: [1, 1, tokens_per_device, hidden] tile layout (router input).
        tt_x_tokens: [tokens_per_device, 1, 1, hidden] row-major bf16 DRAM (dispatch input).
        Returns [1, 1, tokens_per_device, hidden] when MoEVerify completes ETP8 AllReduce, else [1, 1, tokens_per_device, hidden / mesh_cols]."""
        self._l1("start")
        if self._verify_layer is not None:
            if ft_defer:
                raise ValueError("MoEVerify returns the completed ETP8-reduced output and does not defer reduce-scatter")
            retain = os.environ.get("DSV41_DROP_LAST_ROUTING") != "1"
            capture = ROUTE_LOG is not None and ROUTE_ON[0]
            outputs = None
            if forced_routing is None and (retain or capture):
                rows = int(tt_x_tokens.shape[0])
                outputs = self._verify_routes
                if outputs is None or int(outputs[0].shape[0]) != rows:
                    outputs = self._verify_layer.allocate_routes(rows)
                if retain:
                    self._verify_routes = outputs
            out = self._verify_layer.forward(
                tt_x_tokens, fold=fold, forced_routing=forced_routing, route_outputs=outputs
            )
            routes = forced_routing if forced_routing is not None else outputs
            if retain:
                self.last_routing = routes
            if capture:
                ROUTE_LOG.append(_read_rows(self.mesh_device, routes[1]))
            self._l1("after verify")
            return out
        if (
            forced_routing is not None
        ):  # (scores bf16 RM [T,1,1,k], indices uint16 RM [T,1,1,k]) -- bypass the router (diagnostics)
            tt_scores, tt_indices = forced_routing
        else:
            tt_scores, tt_indices = self.gate.forward(tt_x_gate)
        if __import__("os").environ.get("DSV41_DROP_LAST_ROUTING") != "1":
            # for debugging / error-budget tests. DSV41_DROP_LAST_ROUTING=1 (the load-based trace entries): not kept, the router outputs stay L1 tensors (128 B/bank per MoE layer per runner view of
            # PERSISTENT L1, which the prefill programs' static circular buffers need free: 'Statically allocated circular buffers ... clash')
            self.last_routing = (tt_scores, tt_indices)
        if (
            ROUTE_LOG is not None and ROUTE_ON[0]
        ):  # DSV41_ROUTE_CAPTURE=1 (eager decode only): host copy of the REAL routed expert ids, one entry per call
            ROUTE_LOG.append(_read_rows(self.mesh_device, tt_indices))
        self._l1("after gate")
        if tt_indices.dtype != ttnn.uint16:
            tt_indices = ttnn.typecast(tt_indices, ttnn.uint16)
        if tt_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            tt_indices = ttnn.to_layout(tt_indices, ttnn.ROW_MAJOR_LAYOUT)
        if tt_scores.dtype != ttnn.bfloat16:
            tt_scores = ttnn.typecast(tt_scores, ttnn.bfloat16)
        if tt_scores.layout != ttnn.ROW_MAJOR_LAYOUT:
            tt_scores = ttnn.to_layout(tt_scores, ttnn.ROW_MAJOR_LAYOUT)
        self._l1("after typecasts")
        self.decode.fold = fold
        self.decode.ft_defer = ft_defer
        try:
            out = self.decode.forward(tt_x=tt_x_tokens, tt_scores=tt_scores, tt_indices=tt_indices, layer_id=0)
        finally:
            self.decode.fold = None
            self.decode.ft_defer = False
        self._l1("after decode")
        return out
