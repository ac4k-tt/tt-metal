# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build the selected serving profile and prepare its graph set in allocation order."""

import os
import time

import torch
from loguru import logger

from ..prefill import driver as PD
from . import prefill as service_prefill
from .capabilities import (
    _backbone_layers,
    _DEFAULT_BFP8_WEIGHTS,
    _apc_on,
    _apc_paged_on,
    _interleave_on,
    _resolve_weights_dir,
    _struct_mask_on,
    _validate_prefill_mode,
    verify_admission,
)
from ..upstream.flash.tt import admit_shadow as AS
from ..upstream.flash.tt import specso as SO
from ..upstream.flash.tt import vllm_state as VS
from ..upstream.flash.tt.prefill_waves import (
    protect_partial_on,
    resume_record_on,
    sliver_extend_on,
)


def build(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs):
    """Build the 40-layer (``DSV41_LAYERS``) model on a logical DP4 × TP8 mesh for ``max_batch_size`` (= max_num_seqs) requests of up to ``max_seq_len`` tokens."""
    _validate_prefill_mode()  # Direct callers can bypass the plugin's capability check.
    mesh = tuple(mesh_device.shape)
    if mesh != (VS.MESH_ROWS, 8):
        raise ValueError(f"DeepSeek-V4.1-Flash needs a logical DP4 x TP8 mesh on Blackhole Galaxy, got {mesh}")
    if tt_data_parallel != 1:
        raise ValueError("DeepSeek-V4.1-Flash does not support data parallelism (tt_data_parallel must be 1)")
    verify = os.environ.get("DSV41_AC4K_VERIFY") == "1"
    spec_k = cls.configured_spec_k()
    if verify:
        _, reason = verify_admission(cls, max_batch_size, spec_k)
        if reason:
            raise ValueError(reason)
        if os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", _DEFAULT_BFP8_WEIGHTS) != "0":
            raise ValueError("Ac4kVerify requires shared EP4 down4 weights (MOE_COMPUTE_BFP8_WEIGHTS=0)")
    B = VS.padded_batch(max_batch_size)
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
    # Select the draft ring capacity before the model and its paged pool are built.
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
        from ..upstream.flash.tt import prefill_single as _ps

        on_, why_ = _ps.resolve_server_default(os.environ.get("DSV41_VLLM_CHUNK", "512"), max_seq_len)
        if on_:
            logger.info(f"DSV4.1 vLLM: single-trace chunked prefill ON ({why_}); no per-width prefill contexts")
        else:
            logger.warning(
                f"DSV4.1 vLLM: single-trace chunked prefill OFF ({why_}): per-S_pad chunk traces / small contexts as before"
            )
    from models.tt_transformers.tt.common import PagedAttentionConfig

    from ..common import create_tt_model
    from ..generator import Generator
    from ..upstream.flash.tt.common import default_page_params

    layer_ids = list(_backbone_layers())
    if _interleave_on():
        # the prefill windows cover positions up to S_pad (a multiple of the chunk) and the RoPE tables of the model reach max_ctx + 128: round the model context up
        chunk = int(os.environ.get("DSV41_VLLM_CHUNK", "512"))
        max_seq_len = -(-int(max_seq_len) // chunk) * chunk
    U = B // VS.MESH_ROWS
    page_params = default_page_params(max_seq_len, U)
    if _apc_paged_on():  # the idle pages of the users live outside the block index (tt/apc_paged_model.py)
        from ..upstream.flash.tt import apc_paged_model as _apm

        page_params["page_max_num_blocks_per_dp"] += _apm.extra_pool_pages(U)
    paged = PagedAttentionConfig(
        block_size=page_params["page_block_size"], max_num_blocks=page_params["page_max_num_blocks_per_dp"]
    )
    logger.info(
        f"DSV4.1 vLLM: building {len(layer_ids)} layers, max_num_seqs {max_batch_size} -> batch {B} (U={U}), max_seq_len {max_seq_len}"
    )
    if spec_k:  # speculative verify needs the matmul indexer backend: set it before the indexers are built (tt/spec_policy.force_matmul_backend)
        from ..upstream.flash.tt import spec_policy as _sp

        _sp.force_matmul_backend(max_seq_len)
    args, model, _pool, _ = create_tt_model(
        mesh_device, B, max_seq_len, paged, layer_ids=layer_ids, log=lambda m: logger.info(m)
    )
    generator = Generator([model], [args], mesh_device, tokenizer=args.tokenizer)
    if spec_k:
        from ..upstream.flash.tt import spec_policy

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
            from ..upstream.flash.tt.spec_adapt import AdaptiveVerify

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
            from ..spec_model import SpecRunner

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
            from ..spec_model import SpecRunner

            if not adapt_ks:
                raise ValueError("DSV41_LOAD_TRACES needs the adaptive verification length (DSV41_VLLM_SPEC_ADAPT=1)")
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


def initialize(adapter, generator, max_num_seqs, max_seq_len, *, vllm_config=None):
    adapter.generator = generator  # tt/generator.Generator (auto_chunk); the model is generator.m
    adapter.m = generator.m
    adapter.max_num_seqs, adapter.max_seq_len = int(max_num_seqs), int(max_seq_len)
    adapter.B = int(adapter.m.B)
    from ..config import profile
    from ..prefill.schedule import AdaptiveSlots

    slots = AdaptiveSlots if profile().adaptive_prefill and PD.enabled() else VS.SlotTable
    adapter.slots = slots(adapter.max_num_seqs, adapter.B)
    adapter.book = VS.TokenBook(adapter.B, adapter.max_seq_len + 1024)
    adapter.interleave = _interleave_on()
    if _apc_on() and hasattr(adapter.m, "enable_apc"):
        apc = adapter.m.enable_apc(
            int(float(os.environ.get("DSV41_APC_GB", "50")) * 2**30), os.environ.get("DSV41_APC_POLICY", "pow2")
        )
        if apc is not None:  # (None: the model refused, e.g. read mode with an fp8 pool)
            logger.info(
                f"DSV4.1 prefix caching ON: snapshot policy {apc.policy}, host budget {apc.store.budget / 2**30:.1f} GiB"
            )
    if PD.enabled():  # pone: the composed P-only flags (tt/pone_wire.py) before the APC and the P backend read them
        from ..upstream.flash.tt import pone_wire as _pw

        _pw.compose_env(log=logger.info)
    adapter.paged = None
    if _apc_paged_on() and hasattr(adapter.m, "enable_apc_paged"):
        adapter.paged = adapter.m.enable_apc_paged(free_fn=adapter._free_users_of_row)
        if adapter.paged is not None:
            try:
                from vllm_tt_plugin import prefix_hooks as _ph

                _ph.set_prefix_hook(adapter.paged.hook)
                logger.info(
                    "DSV4.1 paged prefix cache ON: the scheduler asks the model's block index (prefix_cache_hit_policy=model)"
                )
            except ImportError:
                logger.warning(
                    "DSV4.1 paged prefix cache: the plugin has no prefix_hooks module: no hits (commits only)"
                )
    adapter.inprog = VS.PrefillTracker()  # users prefilled in chunks and not decoding yet (interleave mode)
    adapter.pp = service_prefill.build(adapter)  # pone (DSV41_PONE=1): the P-only prefill driver, else None
    if AS.Q is not None:
        AS.Q.log = logger.info
        logger.info(
            f"DSV4.1 admit shadow on: prehash={AS.prehash_on()} prebind={AS.shadow_prebind_on()} budget cap {AS.Q.cap} ms guard {AS.Q.guard} ms "
            f"prebind in budget={AS.Q.must_in_budget}"
        )
    # DSV41_PREFILL_ROW_AWARE=1 (default off; only effective with few prefill slots per mesh row, DSV41_PREFILL_UP < users per row): place a new prompt only into a mesh row without an
    # in-progress prompt, bind the continuations of a call before claiming users for its new prompts (the plugin shifts state slots when the first finisher starts decoding), and tell the
    # plugin how many prompts the rows can still hold (``prefill_row_capacity``). Off = the shipped placement, unchanged.
    adapter.row_aware = os.environ.get("DSV41_PREFILL_ROW_AWARE", "0") == "1"
    # DSV41_PIECE_LAG=1 (default off): a prefill piece that does not end its prompt is cut back to a chunk boundary (and before an image span); vLLM's next piece (it believes the piece
    # reached its own end) resumes at the model's carried end instead of recomputing the whole prompt from position 0 (IMAGE_CUT_NOTES.md)
    adapter.piece_lag = os.environ.get("DSV41_PIECE_LAG", "0") == "1"
    # DSV41_PROTECT_PARTIAL=1 (default off, live DSV41_PROTECT_PARTIAL_FILE; tt/prefill_waves.protect_partial_on): partly prefilled prompts keep their carried state (T24, see _full_rows, _free_users_of_row,
    # _lag_start, the hit extension in _prefill_interleaved and prefill_waves.slot_alloc(cheapest=True))
    adapter.protect = protect_partial_on()
    adapter.protect_stats = {
        "extended_hits": 0,
        "ahead_resumes": 0,
        "record_resumes": 0,
        "record_resume_tokens": 0,
        "record_misses": 0,
    }
    adapter.resume_record = resume_record_on()
    adapter.sliver = sliver_extend_on()
    adapter.final_seen = False  # the plugin sent prefill_final flags at least once
    adapter.pf_done = set()  # users whose last prefill piece ended their prompt (decoding / about to decode): their prefill slot holds nothing to protect
    adapter.row_stats = {"placed": 0, "conflicts": 0}
    adapter.s_pad_cur = 0
    adapter.s_pad_policy = os.environ.get("DSV41_VLLM_S_PAD", "bucket")
    adapter.kv_cache = None
    adapter.spec = getattr(
        generator, "spec", None
    )  # fixed-k SpecRunner / AdaptiveVerify (speculative_config) or None (plain decode)
    adapter.spec_adapt = None
    adapter.lazy_draft = (
        os.environ.get("DSV41_LAZY_DRAFT", "0") == "1"
    )  # (needs DSV41_SPLIT_TAIL=1: without a pending split tail every proposal is eager)
    adapter.spec_k = adapter.spec.k if adapter.spec is not None else 0
    adapter.spec_bucket_calls = {}
    adapter.spec_buckets = dict(
        getattr(generator, "spec_buckets", {}) or {}
    )  # {users per mesh row: SpecRunner of that bucket}
    # load-based decode traces (DSV41_LOAD_TRACES=1): {users per mesh row Ub: {k: SpecRunner}} next to the full adaptive set
    adapter.spec_bucket_sets = dict(getattr(generator, "spec_bucket_sets", {}) or {})
    if adapter.spec is not None:
        adapter.spec_drafts = torch.zeros(
            adapter.B, adapter.spec.k, dtype=torch.int32
        )  # next proposal per physical slot (the last round / the seeding)
        adapter.spec_adapt = (
            adapter.spec if hasattr(adapter.spec, "runner_for") else None
        )  # adaptive verification length (tt/spec_adapt.py)
        adapter.spec_conf = torch.zeros(
            adapter.B, adapter.spec.k
        )  # the draft head's acceptance probability of each of those drafts (adaptive choice)
        adapter.choose_hist = {}
        adapter.spec_last = torch.full((adapter.B,), -1, dtype=torch.long)  # the committed token those drafts continue
        adapter.spec_has = torch.zeros(adapter.B, dtype=torch.bool)
        # speculation applies to requests with ISL <= DSV41_VLLM_SPEC_ISL_MAX: longer requests of the same server run plain (draftless rounds / ordinary decode steps). Default: no limit below the
        # context of the build (the server only starts speculating when max_model_len fits the spec runners; it used to be 32768, so every deeper prompt decoded plain: 66-74 ms per token at
        # 32k-250k and 98 ms at 1M, while speculating takes ~31 ms at 32k-250k)
        adapter.spec_ok = torch.ones(adapter.B, dtype=torch.bool)
        adapter.spec_isl_max = int(os.environ.get("DSV41_VLLM_SPEC_ISL_MAX", str(1 << 30)))
        adapter.spec_stats = {"rounds": 0, "accepted": 0, "rows": 0}
    adapter.sample_stats = {"rows": 0}
    # the plugin reads this once at runner init: True = every verify runner of the launch holds the persistent grammar mask buffer + masked sampler trace (else M0 behaviour)
    adapter.verify_grammar_enabled = bool(
        adapter.spec is not None
        and _struct_mask_on()
        and all(
            getattr(r, "mask_on", False)
            for r in (adapter.spec.all_runners() if hasattr(adapter.spec, "all_runners") else [adapter.spec])
            + list(adapter.spec_buckets.values())
            + [r_ for rs_ in adapter.spec_bucket_sets.values() for r_ in rs_.values()]
        )
    )
    # M2: per-position masks (a restricted row may carry drafts; column j = the grammar state after j drafts): the plugin reads this next to ``verify_grammar_enabled``
    adapter.verify_grammar_positions = bool(
        adapter.verify_grammar_enabled and os.environ.get("DSV41_STRUCTURED_M2", "0") == "1"
    )
    adapter.verify_grammar_draft_masks = bool(adapter.verify_grammar_enabled and SO.specso_on())
    adapter.vision = adapter.vbook = None  # image input (init_vision, DSV41_VISION=1)
    adapter.gens = {}  # seeded per-request generators by model user
    adapter.rng = torch.Generator().manual_seed(int(os.environ.get("DSV41_VLLM_SAMPLE_SEED", "9472")))
    adapter.timing = {}
    adapter._warm = False
    adapter._calls = {"prefill": 0, "decode": 0}
    # decode buckets (VLLM_BUCKETS_NOTES.md): a step runs at the smallest supported batch 4 x U' (users u < U' of every mesh row) that covers the live requests
    adapter.U = int(getattr(adapter.m, "U", adapter.B // VS.MESH_ROWS))
    adapter.bucketing = (
        os.environ.get("DSV41_VLLM_BUCKETING", "1") == "1"
        and adapter.interleave
        and adapter.spec is None
        and hasattr(adapter.m, "warm_serving")
    )
    adapter.bucket_users = (
        VS.decode_buckets(adapter.U, spec=os.environ.get("DSV41_VLLM_BUCKETS")) if adapter.bucketing else [adapter.U]
    )
    adapter.bucket_calls = {}
    # compaction (DSV41_VLLM_COMPACT=1, default off): a straggler at a high in-row index pins a big bucket after the other requests finished; once the live set would fit a smaller
    # bucket for COMPACT_STEPS consecutive decode steps its context is re-prefilled into a free low user (cost: one prefill of the context, the request's state is then the prefill's)
    adapter.compact = os.environ.get("DSV41_VLLM_COMPACT", "0") == "1" and adapter.bucketing
    adapter.compact_steps = int(os.environ.get("DSV41_VLLM_COMPACT_STEPS", "32"))
    adapter.compact_ctx = int(os.environ.get("DSV41_VLLM_COMPACT_CTX", "4096"))
    adapter._compact_wait = 0
    adapter.compact_moves = 0


def warm_serving(adapter):
    """Allocate / compile / capture everything before the first request (``Model.warm_serving``): the prefill chunk trace at a FIXED S_pad (``DSV41_VLLM_S_PAD`` tokens, default the model
    context) and the decode traces of every bucket, so that serving only replays traces (no device allocation while a trace is captured).
    """
    chunk = adapter._interleave_chunk()
    fixed = os.environ.get("DSV41_VLLM_S_PAD", "")
    s_pad = int(fixed) if fixed.isdigit() else int(adapter.m.max_ctx)
    s_pad = -(-s_pad // chunk) * chunk
    s_pad = min(s_pad, int(adapter.m.max_ctx) + 128)
    adapter.s_pad_policy = str(s_pad)
    adapter.s_pad_cur = s_pad
    logger.info(f"DSV4.1 vLLM: warm-up (chunk {chunk}, S_pad {s_pad}, decode buckets U' {adapter.bucket_users})")
    t0 = time.perf_counter()
    extra = []
    if (
        not fixed.isdigit()
        and os.environ.get("DSV41_PF_SINGLE", "0")
        != "1"  # (the single chunk trace serves every width: no small context)
        and os.environ.get("DSV41_PF_SMALL_BUCKET", "1") == "1"
        and adapter.m.max_ctx >= int(os.environ.get("DSV41_PF_SMALL_MIN_CTX", "524288"))
    ):
        # DEFAULT ON for max context >= 524288 (DSV41_PF_SMALL_BUCKET=0 disables; verified at 4 users / 1M with the 16384 context + lean mask): prompts whose first call is certainly the whole prompt replay a chunk
        # trace of a SMALL S_pad (default 32768) instead of the max-context one (``Model.prefill_interleaved``)
        sm = int(os.environ.get("DSV41_PF_SMALL_SPAD", "16384"))
        sm = -(-sm // chunk) * chunk
        if sm < s_pad:
            extra = [sm]
            # what the build needs to fit the DRAM next to the second context (read at call time): tile-native key export, bf16 decode score mask
            os.environ.setdefault("DSV41_KEY_EXPORT_FILL", "1")
            os.environ.setdefault("DSV41_MASK_LEAN", "1")
    adapter.m.warm_serving(chunk, s_pad, [u for u in adapter.bucket_users if u < adapter.U], extra)
    if adapter.spec is not None:
        # every spec runner was compiled at load (before any trace exists): capture their traces NOW, after the prefill chunk trace and the decode traces, and never release them:
        # no prefill / decode call allocates device memory afterwards, so nothing needs a recapture per request
        import ttnn

        from ..upstream.flash.tt.decode_buckets import corruptible

        capture_list = adapter._spec_runners() + adapter._bucket_runners()
        if os.environ.get("DSV41_VLLM_SPEC_CAPTURE_ORDER") == "desc":
            capture_list = capture_list[::-1]  # (debugging: capture the largest k first)
        for r_ in capture_list:
            with corruptible(adapter.m.md):
                r_.snaps = r_.dec.snapshot_states()
                r_.capture_trace()
                if adapter.spec_adapt is not None and int(os.environ.get("DSV41_SPEC_CALIB", "3")) > 0:
                    # round time of every runner (the adaptive choice scores E[tokens] / round time): replays of the captured block on the idle model, state restored
                    r_.calibrate(
                        torch.zeros(r_.B, r_.n, dtype=torch.long),
                        torch.full((r_.B,), 130, dtype=torch.long),
                        int(os.environ.get("DSV41_SPEC_CALIB", "3")),
                    )
            # All remaining graphs have persistent storage. Calibration snapshots
            # are local to a single capture and can now be reclaimed.
            for _, snapshot in r_.snaps:
                if snapshot is not None:
                    ttnn.deallocate(snapshot)
            r_.snaps = None
        if adapter.spec_adapt is not None:
            adapter.spec._after_seed()
            for (
                Ub_,
                rs_,
            ) in adapter.spec_bucket_sets.items():  # per-bucket round-time tables (the calibration of each capture)
                if all(r_.round_ms is not None for r_ in rs_.values()):
                    adapter.spec.set_bucket_times(Ub_, {k_: r_.round_ms for k_, r_ in rs_.items()})
            if adapter.spec_bucket_sets:
                logger.info(
                    f"spec adapt: per-bucket round-time tables (ms) {dict((Ub_, dict(sorted(t_.items()))) for Ub_, t_ in sorted(adapter.spec.btimes.items()))}"
                )
        logger.info(
            f"DSV4.1 vLLM: spec traces captured ({len(adapter._spec_runners()) + len(adapter._bucket_runners())} runner(s))"
        )
    if (
        hasattr(adapter.m, "warm_requests")
        and os.environ.get("DSV41_WARM_REQUESTS", "1") == "1"
        and os.environ.get("DSV41_PF_SINGLE", "0") == "1"
    ):
        # one synthetic multi-window request with the prefix cache on (also in a speculative launch: ``warmup_model_decode`` never runs one there), after every trace exists
        dt_, dn_ = adapter.m.warm_requests(chunk)
        logger.info(f"DSV4.1 vLLM: synthetic warm-up request took {dt_:.1f} s ({dn_} new program(s))")
    pa_ = adapter.m.__dict__.get("apc_paged") if hasattr(adapter.m, "__dict__") else None
    if pa_ is not None:
        pa_.warm_xrow_late()
    adapter._warm = True
    logger.info(f"DSV4.1 vLLM: warm-up done in {time.perf_counter() - t0:.1f} s")
    if hasattr(adapter.m, "mem_report"):
        adapter.m.mem_report("after the vLLM warm-up (spec traces captured)")
