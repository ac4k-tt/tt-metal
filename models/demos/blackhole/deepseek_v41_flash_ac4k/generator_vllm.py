# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
import time

import torch
from loguru import logger

from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as _tt
from models.demos.blackhole.deepseek_v41_flash.tt import lazy_draft
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS
from models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm import (
    _apc_paged_on,
    _interleave_on,
    _register_mm,
    _resolve_weights_dir,
)

from .config import VERIFY_BATCHES

_DEFAULT_BFP8_WEIGHTS = "1"


def _backbone_layers():
    first, _, last = os.environ.get("DSV41_LAYERS", "0-39").partition("-")
    return range(int(first), int(last or first) + 1)


def _validate_prefill_mode():
    from .galaxy_topology import ac4k_prefill_enabled

    sp4 = ac4k_prefill_enabled()
    if PD.enabled() and not sp4:
        raise ValueError("AC4K requires DSV41_PONE=0 outside the sp4-prefill profile")
    return sp4


def _fabric_capabilities():
    """SP4 Prefill and the fused EP4 backbone both need whole-row packets."""
    from models.demos.blackhole.deepseek_v41_flash.tt import layer_fmt

    from .config import EP4_PAYLOAD_BYTES
    from .galaxy_topology import ep4_etp8_enabled

    sp4 = _validate_prefill_mode()
    if not ep4_etp8_enabled():
        return {}
    if not sp4:
        if layer_fmt.mixed_active():
            if not any(layer_fmt.bfp4_layer(layer) for layer in _backbone_layers()):
                return {}
        elif os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", _DEFAULT_BFP8_WEIGHTS) != "0":
            return {}
    import ttnn

    router_config = ttnn.FabricRouterConfig()
    router_config.max_packet_payload_size_bytes = EP4_PAYLOAD_BYTES
    return {"fabric_config": {"router_config": router_config}}


def _detach_prefix_hook(adapter):
    """The scheduler hook holds the APC index and its entire model alive."""
    paged = getattr(adapter, "paged", None)
    if paged is None:
        return
    try:
        from vllm_tt_plugin import prefix_hooks
    except ImportError:
        return
    if prefix_hooks.get_prefix_hook() is paged.hook:
        prefix_hooks.set_prefix_hook(None)


class _TextContinuation:
    """Request-local view for the release driver, which drains P before every VisionBook update."""

    __slots__ = ("adapter",)
    vbook = None

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    @classmethod
    def for_step(cls, adapter, tokens, start_pos, kwargs):
        # Leave admissions, image state transitions, mixed steps and retries
        # to the ordinary path. Only bypass the tower's fence on a text
        # continuation which keeps the same physical user and CQ0 ordering.
        pp = adapter.pp
        if (getattr(pp, "graph", None) is None or not pp.inflight() or int(tokens.shape[0]) != 1
                or adapter.vbook is None or adapter.vbook.seqs or start_pos is None):
            return adapter
        ids = kwargs.get("request_ids")
        if not ids or len(ids) != 1:
            return adapter
        user = pp.user_of(ids[0])
        if user is None or pp.lc.state(user) != PD.PREFILL or int(start_pos[0]) != pp.reported(user):
            return adapter
        if adapter._mm_spans(kwargs, 0) or adapter._mm_row(kwargs, 0)[0] is not None:
            return adapter
        return cls(adapter)


class _ModelCapabilities:
    """Allow discovery alongside the official P-only model. Resolve once before device setup."""

    def __get__(self, instance, owner):
        capabilities = {**_tt.DeepseekV41ForCausalLM.model_capabilities, **_fabric_capabilities()}
        owner.model_capabilities = capabilities
        return capabilities


@_register_mm
class DeepseekV41ForCausalLM(_tt.DeepseekV41ForCausalLM):
    model_capabilities = _ModelCapabilities()

    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
            if self.pp is not None:
                from .prefill.schedule import AdaptivePrefill, AdaptiveSlots

                self.pp = self.m.compile_prefill(self.pp)
                if isinstance(self.pp, AdaptivePrefill):
                    self.slots = AdaptiveSlots(self.max_num_seqs, self.B)
        except Exception:
            _detach_prefix_hook(self)
            raise

    def release_persistent_capture(self):
        """Drain the pending draft read before the worker retires all model graphs."""
        from .prefill.graph import Ac4kPrefill

        model = getattr(self, "m", None)
        if model is not None:
            try:
                self._resolve_tail()
                model.close_graphs()
            finally:
                _detach_prefix_hook(self)
        else:
            Ac4kPrefill.release_dp(getattr(self, "pp", None))

    def prefill_forward(
        self,
        tokens,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        empty_slots=None,
        enable_trace=True,
        sampling_params=None,
        start_pos=None,
        **kwargs,
    ):
        step = _TextContinuation.for_step(self, tokens, start_pos, kwargs)
        out = _tt.DeepseekV41ForCausalLM.prefill_forward(
            step,
            tokens,
            page_table,
            kv_cache,
            prompt_lens,
            empty_slots,
            enable_trace,
            sampling_params,
            start_pos,
            **kwargs,
        )
        # If every final was handed back to the scheduler, P has no logit
        # row from which to infer the vocabulary width. The plugin checks
        # the width before discarding retries and non-final rows.
        if getattr(self.pp, "graph", None) is None or out.ndim != 3 or out.shape[-1] != 0:
            return out
        finals = kwargs.get("prefill_final")
        if empty_slots is not None and finals is not None and any(finals):
            dropped = self.pp.retried | self.pp.restarted
            if all(
                not done or self.slots.physical(int(s)) in dropped for s, done in zip(empty_slots, finals, strict=True)
            ):
                return out.new_zeros((out.shape[0], 1, self.m.args.vocab_size))
        return out

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        """Build the 40-layer (``DSV41_LAYERS``) model on the 4x8 mesh for ``max_batch_size`` (= max_num_seqs) requests of up to ``max_seq_len`` tokens."""
        _validate_prefill_mode()  # Direct callers can bypass the plugin's capability check.
        mesh = tuple(mesh_device.shape)
        if mesh != (VS.MESH_ROWS, 8):
            raise ValueError(f"DeepSeek-V4.1-Flash needs a logical DP4 x TP8 mesh on Blackhole Galaxy, got {mesh}")
        if tt_data_parallel != 1:
            raise ValueError("DeepSeek-V4.1-Flash does not support data parallelism (tt_data_parallel must be 1)")
        B = VS.padded_batch(max_batch_size)
        verify = os.environ.get("DSV41_AC4K_VERIFY") == "1"
        if verify and max_batch_size not in VERIFY_BATCHES:
            raise ValueError("Ac4kVerify requires max_num_seqs=4, 8 or 16")
        ckpt = _resolve_weights_dir(hf_config)
        if ckpt is not None:
            os.environ.setdefault(
                "DSV41_CKPT", ckpt
            )  # tt/model_args.py reads it at import time: set before the model modules are imported
        if _interleave_on():
            os.environ["DSV41_VLLM_INTERLEAVE"] = "1"
            os.environ.setdefault(
                "DSV41_PREFILL_UP", "1"
            )  # prefill slots per mesh row: 4 prompts per replay, no filler cost
            os.environ.setdefault("DSV41_VLLM_CHUNK", "512")
            os.environ.setdefault(
                "DSV41_MO_OVERLAP", "0"
            )  # the sub-device MoE overlap loads / clears a sub-device manager inside the chunk forward: not capturable as ONE trace (the automatic default turns it on for B 16..32 and max_model_len <= 16384)
            os.environ.setdefault(
                "DSV41_PF_UMASK", "1"
            )  # carried prefill state of users outside a replay stays intact (read when the prefill trace is built)
            if os.environ.get("DSV41_PREFILL_DYN", "1") == "0":
                raise ValueError("DSV41_VLLM_INTERLEAVE needs the traced chunk prefill (DSV41_PREFILL_DYN != 0)")
        # Decode mode of the vLLM interface: PLAIN unless the server runs with a ``speculative_config`` (method custom_class = the plugin's model-owned drafter): then the model is built with a
        # spec-capable pool (DSV41_RING_ROWS=288, chosen by tt/spec_policy at build time) and ONE fixed-k SpecRunner is built before any trace exists. The catalog entry need not carry DSV41_SPEC;
        # an env value is overridden (the interface never uses the demo's adaptive default). MoE compute precision defaults to what the tt-metal demo measurements use.
        spec_k = cls.configured_spec_k()
        if verify:
            if spec_k not in (3, 5) or not set(cls.adaptive_ks(spec_k, B)) <= {3, 5}:
                raise ValueError("Ac4kVerify requires three or five draft tokens")
            if os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", _DEFAULT_BFP8_WEIGHTS) != "0":
                raise ValueError("Ac4kVerify requires shared EP4 down4 weights (MOE_COMPUTE_BFP8_WEIGHTS=0)")
        if os.environ.get("DSV41_SPEC", "0") not in ("", "0", str(spec_k)):
            logger.warning(
                f"DSV41_SPEC={os.environ['DSV41_SPEC']} ignored by the vLLM interface (decode mode: {'spec k=%d' % spec_k if spec_k else 'plain'})"
            )
        os.environ["DSV41_SPEC"] = str(spec_k)
        os.environ.setdefault(
            "DSV41_IDX_SWITCH", "262144"
        )  # spec and plain decode alike: the spec verify needs the matmul indexer backend, which the default switch (65536 entries) drops at max_model_len >= 64k (indexer layers with ratio 1); a plain-decode server on the fused backend at 16 users (U = 4 per mesh row) answered the 8-shot GSM8K prompts wrongly (85.67 % at 131072 tokens, 80.59 % at 262144)
        # Plain decode traces sample with the shared tt_transformers sampler (tt/shared_sampler.py, top-32 candidates, ~4x faster than ours; DSV41_SHARED_SAMPLER=0 selects our full-vocabulary one).
        # Speculative launches too (DSV41_SHARED_SAMPLER_SPEC: the verify trace S, 24 rows per mesh row at 16 users: 1.85 ms against 8.5 ms full-vocabulary): one law (top-32) for every step of a request.
        os.environ.setdefault("DSV41_SHARED_SAMPLER", "1")
        os.environ.setdefault("DSV41_SHARED_SAMPLER_SPEC", "1")
        # Sampling is done INSIDE the decode / verify traces (tt/device_sampler.py: temperature, top-k, top-p over the full vocabulary, per-row parameters and uniform draws uploaded with the step):
        # no device top-k candidates, no host draw, no full-row fallback (DSV41_DEV_CAND_K / DSV41_SPEC_CAND_K stay 0).
        os.environ.setdefault("MOE_COMPUTE_FP32_ACC", "1")
        os.environ.setdefault("MOE_COMPUTE_BFP8_WEIGHTS", _DEFAULT_BFP8_WEIGHTS)
        max_seq_len = cls.bounded_max_seq_len(max_seq_len, B)
        if _interleave_on():
            # ONE traced prefill chunk (tt/prefill_single.py) replayed for every chunk of every prompt, instead of a chunk trace per padded prompt width (+ the DSV41_PF_SMALL_BUCKET contexts). Decided here,
            # before the prefill state is built, and never flipped afterwards.
            from models.demos.blackhole.deepseek_v41_flash.tt import prefill_single as _ps

            on_, why_ = _ps.resolve_server_default(os.environ.get("DSV41_VLLM_CHUNK", "512"), max_seq_len)
            if on_:
                logger.info(f"DSV4.1 vLLM: single-trace chunked prefill ON ({why_}); no per-width prefill contexts")
            else:
                logger.warning(
                    f"DSV4.1 vLLM: single-trace chunked prefill OFF ({why_}): per-S_pad chunk traces / small contexts as before"
                )
        from models.demos.blackhole.deepseek_v41_flash.tt.common import default_page_params
        from models.tt_transformers.tt.common import PagedAttentionConfig

        from .common import create_tt_model
        from .generator import Generator

        layer_ids = list(_backbone_layers())
        if _interleave_on():
            # the prefill windows cover positions up to S_pad (a multiple of the chunk) and the RoPE tables of the model reach max_ctx + 128: round the model context up
            chunk = int(os.environ.get("DSV41_VLLM_CHUNK", "512"))
            max_seq_len = -(-int(max_seq_len) // chunk) * chunk
        U = B // VS.MESH_ROWS
        page_params = default_page_params(max_seq_len, U)
        if _apc_paged_on():  # the idle pages of the users live outside the block index (tt/apc_paged_model.py)
            from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as _apm

            page_params["page_max_num_blocks_per_dp"] += _apm.extra_pool_pages(U)
        paged = PagedAttentionConfig(
            block_size=page_params["page_block_size"], max_num_blocks=page_params["page_max_num_blocks_per_dp"]
        )
        logger.info(
            f"DSV4.1 vLLM: building {len(layer_ids)} layers, max_num_seqs {max_batch_size} -> batch {B} (U={U}), max_seq_len {max_seq_len}"
        )
        if (
            spec_k
        ):  # speculative verify needs the matmul indexer backend: set it before the indexers are built (tt/spec_policy.force_matmul_backend)
            from models.demos.blackhole.deepseek_v41_flash.tt import spec_policy as _sp

            _sp.force_matmul_backend(max_seq_len)
        args, model, _pool, _ = create_tt_model(
            mesh_device, B, max_seq_len, paged, layer_ids=layer_ids, log=lambda m: logger.info(m)
        )
        generator = Generator([model], [args], mesh_device, tokenizer=args.tokenizer)
        if spec_k:
            from models.demos.blackhole.deepseek_v41_flash.tt import spec_policy

            adapt_ks = cls.adaptive_ks(spec_k, B)
            if adapt_ks:
                generator.spec_choice = spec_policy.SpecChoice(
                    "adaptive",
                    max(adapt_ks),
                    adapt_ks,
                    False,
                    "vLLM speculative_config (model-owned drafter), adaptive verification length (DSV41_VLLM_SPEC_ADAPT)",
                    True,
                    ring_rows=spec_policy.RING_ROWS_SPEC,
                )
            else:
                generator.spec_choice = spec_policy.SpecChoice(
                    "fixed",
                    spec_k,
                    [],
                    False,
                    "vLLM speculative_config (model-owned drafter)",
                    True,
                    ring_rows=spec_policy.RING_ROWS_SPEC,
                )
            # BEFORE any prefill / decode trace exists: persistent tensors allocated after a captured trace can sit on its scratch memory (demo DSV41_SPEC_EARLY)
            generator.enable_spec(spec_k)
            if adapt_ks:
                from models.demos.blackhole.deepseek_v41_flash.tt.spec_adapt import AdaptiveVerify

                generator.spec = AdaptiveVerify(generator.spec, log=lambda m: logger.info(m))
            # compile pass of the verify round NOW, before any trace exists: it creates every lazily built persistent tensor (packed inputs, Engram rows, per-T constants); the lazy first use
            # in ``_spec_seed`` ran it after the prefill trace was captured: a persistent tensor allocated under a live trace is clobbered by its replays (hang on the first request)
            sp = generator.spec
            pm_ = getattr(generator.m, "prefill_model", None)
            if pm_ is not None and os.environ.get("DSV41_VLLM_EARLY_TEARDOWN", "1") == "1":
                # the build-time prefill state (~401 MiB/bank at 1M) is released by ``warm_serving`` anyway before the chunk trace is captured: free it BEFORE the verify compile pass, whose 16 MiB/bank
                # temporaries otherwise do not fit next to a bf16 KV pool (paged read mode: +161 MiB/bank at B=4 / 1M; "Out of Memory ... 67 MB" in SpecRunner.prepare). A no-op later.
                pm_.teardown_dyn()
            if not generator.m.workspace.gather_prefill_weights:
                generator.m._admit_idle()
                generator.m.compile_spec(sp, torch.full((B,), 130, dtype=torch.long))
            generator.spec_buckets = {}
            dr = sp.seedr.drafter_root if adapt_ks else sp.drafter_root
            if adapt_ks and getattr(dr, "G", 1) > 1:
                raise ValueError(
                    "DSV41_VLLM_SPEC_ADAPT needs one drafter chunk (4 users per drafter pass: batch 4); a batch with decode buckets runs the fixed-k verify (DSV41_VLLM_SPEC_ADAPT=0)"
                )
            if not verify and os.environ.get("DSV41_VLLM_BUCKETING", "1") == "1" and getattr(dr, "G", 1) > 1:
                # decode buckets of the verify round (VLLM_BUCKETS_NOTES.md): the users u < Ub of every mesh row, Ub a multiple of the drafter chunk (4): one runner per bucket sharing the
                # weights, the pool and the drafter rings; every runner is COMPILED here, before any trace exists (the traces are captured after each seeding)
                from .spec_model import SpecRunner

                for g in range(1, dr.G):
                    Ub = dr.Uc * g
                    br = SpecRunner(generator.m, sp.k, drafter=dr.first(g), Ub=Ub)
                    br.prepare(
                        torch.zeros(VS.MESH_ROWS * Ub, br.n, dtype=torch.long),
                        torch.full((VS.MESH_ROWS * Ub,), 130, dtype=torch.long),
                    )
                    generator.spec_buckets[Ub] = br
                    logger.info(f"DSV4.1 vLLM: spec decode bucket B'={VS.MESH_ROWS * Ub} compiled")
            generator.spec_bucket_sets = {}
            if not verify and os.environ.get("DSV41_LOAD_TRACES", "0") == "1":
                # load-based decode traces (DSV41_LOAD_TRACES=1, default off): next to the full trace, one adaptive runner set per bucket of Ub < U users per mesh row (DSV41_LOAD_TRACE_BUCKETS, default
                # 1,2 = B=4 / B=8 at B=16; at B=8: 1). A round runs the smallest set that covers the live users (``_spec_verify``); every runner shares the weights, the pool, the rings and
                # the drafter caches of the full ones (DSparkDrafter.view_users). Every runner is COMPILED here, before any trace exists.
                from .spec_model import SpecRunner

                if not adapt_ks:
                    raise ValueError(
                        "DSV41_LOAD_TRACES needs the adaptive verification length (DSV41_VLLM_SPEC_ADAPT=1)"
                    )
                if getattr(dr, "G", 1) != 1:
                    raise ValueError("DSV41_LOAD_TRACES needs the single-chunk drafter (4 users per mesh row at most)")
                for Ub in sorted({int(x) for x in os.environ.get("DSV41_LOAD_TRACE_BUCKETS", "1,2").split(",") if x}):
                    if Ub >= B // VS.MESH_ROWS:
                        continue
                    dview = dr.view_users(Ub)
                    rset = {}
                    lt_ks = [int(x) for x in os.environ.get("DSV41_LOAD_TRACE_KS", "").split(",") if x]
                    for k_ in [
                        q for q in sp.ks if not lt_ks or q in lt_ks
                    ]:  # DSV41_LOAD_TRACE_KS: the k's of the bucket runners (default all: DRAM ~14 MiB/bank per runner)
                        br = SpecRunner(generator.m, k_, drafter=dview, Ub=Ub)
                        br.prepare(
                            torch.zeros(VS.MESH_ROWS * Ub, br.n, dtype=torch.long),
                            torch.full((VS.MESH_ROWS * Ub,), 130, dtype=torch.long),
                        )
                        rset[k_] = br
                    generator.spec_bucket_sets[Ub] = rset
                    logger.info(
                        f"DSV4.1 vLLM: load-based decode bucket B'={VS.MESH_ROWS * Ub} compiled (k in {sorted(rset)})"
                    )
            logger.info(f"DSV4.1 vLLM: speculative decoding ON, {generator.spec_choice.describe()}")
        return cls(generator, max_batch_size, max_seq_len)._start_graphs(hf_config)

    def _start_graphs(self, hf_config):
        # The caller cannot retire an adapter that never finished startup.
        try:
            if self.spec is not None and self.m.workspace.gather_prefill_weights:
                # The 1M Prefill compile uses temporary KV slabs. Install the
                # Engram shards after those slabs retire, still before any trace.
                self.m._admit_idle()
                self.m.compile_spec(self.spec, torch.full((self.B,), 130, dtype=torch.long))
            self._warm_and_capture(hf_config)
        except Exception:
            self.release_persistent_capture()
            raise
        return self

    def _warm_and_capture(self, hf_config):
        if os.environ.get("DSV41_VISION", "0") == "1":
            self.init_vision(hf_config)
            if (
                self.pp is not None
            ):  # pone: P's image rows straight from rel7's tower on the device (VisionP.attach_tower), before any capture
                from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as _pw

                _pw.attach_vision(self)
        if (self.bucketing or (self.spec is not None and self.interleave)) and os.environ.get(
            "DSV41_VLLM_WARM", "1"
        ) == "1":
            self.warm_serving()
        if self.vision is not None and os.environ.get("DSV41_VISION_TRACE", "1") == "1":
            # the tower's trunk as one trace per patch bucket (1.5x faster than eager for the common images of <= 2048 patches, bit-identical): captured LAST, after every persistent
            # tensor of the process exists and every other trace was captured (tt/vision.py ``capture_traces``)
            t1 = time.perf_counter()
            self.vision.capture_traces()
            logger.info(f"DSV4.1 vLLM: vision tower traces captured in {time.perf_counter() - t1:.1f} s")
            if hasattr(self.m, "mem_report"):
                self.m.mem_report("after the vision traces (end of the build)")
        if self.pp is not None:
            self.m.prefill.capture(
                user=int(os.environ.get("PONE_WIRE_WARM_USER", str(self.m.B - 1))),
                store=True,
                chunks=os.environ.get("PONE_P_TRACE_RUN") == "1",
            )

    def decode_forward(self, tokens, start_pos, *args, **kwargs):
        if not (
            kwargs.get("spec_mode") == "argmax_ids"
            and self.m.ac4k_verify is not None
            and getattr(self, "_tail_pending", None) is not None
            and getattr(self, "_lazy_offer", None)
        ):
            return super().decode_forward(tokens, start_pos, *args, **kwargs)
        # The release drains the last Draft at decode entry. Leave this
        # confirmed offer pending until _spec_verify knows the physical
        # slots, caps and masks. Preserve both surrounding cache operations.
        self._flush_keys("decode")
        result = self._decode_forward_impl(tokens, start_pos, *args, **kwargs)
        if self.pp is not None:
            self.pp.rebuild_tick()
        return result

    def _spec_verify(
        self, tokens, start_pos, num_valid_drafts=None, accepted_counts=None, spec_mode=None, slot_remap=None,
        sampling_params=None, grammar_bitmask=None, **kwargs,
    ):
        def dispatch(remap):
            return super(DeepseekV41ForCausalLM, self)._spec_verify(
                tokens, start_pos, num_valid_drafts, accepted_counts, spec_mode, remap,
                sampling_params, grammar_bitmask, **kwargs,
            )

        verify = self.m.ac4k_verify
        if verify is None:
            return dispatch(slot_remap)
        from .draft.transfer import proposal_transfer

        if slot_remap is not None:
            self.slots.apply_remap(slot_remap)
        starts = start_pos.reshape(tokens.shape[0], -1)[:, 0].tolist()
        counts = num_valid_drafts.reshape(-1).tolist()
        live = [
            (i, self.slots.phys[i], pos, nv)
            for i, (pos, nv) in enumerate(zip(starts, counts, strict=True))
            if pos >= 0
        ]
        users = [row[1] for row in live]
        drafts = [row[3] for row in live]
        shortened = {}
        with proposal_transfer(self, users, drafts, structured=grammar_bitmask is not None):
            lazy = getattr(self, "_lazy_users", ())
            chosen = getattr(self, "_lazy_kk", None)
            for j, (i, p, pos, nv) in enumerate(live):
                if p in lazy:
                    effective = lazy_draft.effective_nv([nv], self.spec.k if chosen is None else chosen)[0]
                    if effective < nv:
                        shortened[i] = effective
                    drafts[j] = effective
                if pos + 1 + drafts[j] > self.m.max_ctx:
                    raise ValueError("offered Verify rows exceed the service context")
            with verify.active_users(users, num_valid_drafts=drafts):
                reply = dispatch(None)
        if shortened and reply.argmax_ids.shape[1] - 1 > min(shortened.values()):
            # The runner answered at a wider width. Clamp the plugin's acceptance
            # walk in logical row order, including any stricter grammar cap.
            ids = reply.argmax_ids
            caps = getattr(ids, "accept_caps", None)
            if caps is None:
                caps = ids.new_full((ids.shape[0],), ids.shape[1] - 1)
            for i, limit in shortened.items():
                caps[i] = min(int(caps[i]), limit)
            ids.accept_caps = caps
        return reply

    def _spec_seed(self, toks_B, lens_B, active_B, first):
        if self.m.ac4k_verify is None:
            return super()._spec_seed(toks_B, lens_B, active_B, first)
        with self.m.ac4k_verify.active_users(active_B.nonzero().flatten().tolist()):
            return super()._spec_seed(toks_B, lens_B, active_B, first)

    def _spec_seed_active(self, items, need=None, draft=True):
        if self.m.ac4k_verify is None:
            return super()._spec_seed_active(items, need, draft)
        with self.m.ac4k_verify.active_users(p for p, _, _ in items):
            return super()._spec_seed_active(items, need, draft)

    def _prefetch_next_feed(self, offer, ids, kk, lastd):
        if self.m.ac4k_verify is None:
            return super()._prefetch_next_feed(offer, ids, kk, lastd)
