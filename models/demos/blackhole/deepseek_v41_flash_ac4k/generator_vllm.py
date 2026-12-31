# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The single vLLM entry point for the AC4K DeepSeek V4.1 Flash service."""

import json
import os
import sys
import time

import torch
from loguru import logger

from .service import prefill as service_prefill
from .service import startup
from .service.capabilities import ModelCapabilities, verify_admission
from .service.interleaved import ChunkedPrefill
from .service.speculative import SpeculativeDecoding
from .upstream.flash.tt import admit_shadow as AS
from .upstream.flash.tt import host1, hostopt
from .upstream.flash.tt import hostloop as HLP
from .upstream.flash.tt import vllm_state as VS
from .upstream.flash.tt.prefill_waves import protect_partial_on

_PAD_TOKEN = 0

try:  # image input (tt/vision_vllm.py): the class is a vLLM multimodal model with its own processor (the checkpoint ships no HF processor)
    from vllm.model_executor.models.interfaces import SupportsMultiModal
    from vllm.multimodal import MULTIMODAL_REGISTRY

    from .upstream.flash.tt.vision_vllm import (
        DSV41DummyInputsBuilder,
        DSV41MultiModalProcessor,
        DSV41ProcessingInfo,
    )

    _register_mm = MULTIMODAL_REGISTRY.register_processor(
        DSV41MultiModalProcessor, info=DSV41ProcessingInfo, dummy_inputs=DSV41DummyInputsBuilder
    )
except ImportError:  # no vLLM in this environment (demo / unit tests)
    SupportsMultiModal = object

    def _register_mm(cls):
        return cls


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


@_register_mm
class DeepseekV41ForCausalLM(SpeculativeDecoding, ChunkedPrefill, SupportsMultiModal):
    """Model-owned graph lifecycle with TT plugin request and cache hooks."""

    model_capabilities = ModelCapabilities()
    MAX_CTX_BY_BATCH = {128: 33280}

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        return startup.build(
            cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel, optimizations, **kwargs
        )

    def __init__(self, generator, max_num_seqs, max_seq_len, *, vllm_config=None):
        try:
            startup.initialize(self, generator, max_num_seqs, max_seq_len, vllm_config=vllm_config)
        except Exception:
            self.release_persistent_capture()
            raise

    def warm_serving(self):
        startup.warm_serving(self)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<｜deepseek_image｜>"
        raise ValueError("Only image modality is supported")

    @staticmethod
    def adaptive_ks(spec_k, batch):
        """Candidate verification lengths of the adaptive speculative decode (tt/spec_adapt.py), [] = the fixed-k runner of today. ``DSV41_VLLM_SPEC_ADAPT``: unset = on for ``num_speculative_tokens`` >= 5 at
        batch 4 (one drafter chunk), 1 = on, 0 = off (exactly the fixed-k path). ``DSV41_VLLM_SPEC_KS`` (default 3,5): the candidates below the plugin's draft length, which always is one of them.
        """
        env = os.environ.get("DSV41_VLLM_SPEC_ADAPT")
        on = (spec_k >= 5 and int(batch) == 4) if env in (None, "") else env == "1"
        if not on or spec_k < 2:
            return []
        ks = {int(x) for x in os.environ.get("DSV41_VLLM_SPEC_KS", "3,5").split(",") if x.strip()}
        ks = sorted({k for k in ks if 0 < k < spec_k} | {spec_k})
        return ks if len(ks) > 1 else []

    @staticmethod
    def configured_spec_k():
        """Draft length of the server's ``speculative_config`` (0 = plain decode). The loader hands ``initialize_vllm_model`` no vLLM config (``get_current_vllm_config`` is the default one in the
        engine process), so the server's own command line is read (sys.argv survives the engine-core spawn); DSV41_VLLM_SPEC_K is an explicit override for scripts / tests.
        """
        env = os.environ.get("DSV41_VLLM_SPEC_K")
        if env:
            return int(env)
        argv = sys.argv
        for i, a in enumerate(argv):
            flag, eq, val = a.partition("=")
            if flag.replace("_", "-") != "--speculative-config":
                continue
            if not eq:
                val = argv[i + 1] if i + 1 < len(argv) else "{}"
            try:
                cfg = json.loads(val)
            except ValueError:
                return 0
            if cfg.get("method") == "custom_class":
                return int(cfg.get("num_speculative_tokens", 0))
        return 0

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        """Validate the requested K before vLLM allocates a worker, with the plain decoder's row cap."""
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        from .upstream.flash.tt import spec_policy

        batch, requested_k = int(max_num_seqs), int(requested_k)
        if os.environ.get("DSV41_AC4K_VERIFY") == "1":
            ks, reason = verify_admission(cls, batch, requested_k)
            if reason:
                return SpecReject(reason, ks)
            B = batch
        else:
            B = VS.padded_batch(batch)
            rows = B // VS.MESH_ROWS
            ks = tuple(k for k in range(1, 6) if rows * (1 + k) <= 32)
            if not ks:
                return SpecReject(f"Batch {B} exceeds the 32-row speculative decoder limit", ())
        U = B // VS.MESH_ROWS
        ctx = getattr(getattr(vllm_config, "model_config", None), "max_model_len", None)
        lim = spec_policy.spec_max_ctx(U)  # DSV41_SPEC_MAX_CTX, when set, is the final word (no second switch needed)
        if ctx is not None and int(ctx) > lim and os.environ.get("DSV41_VLLM_SPEC_GUARD", "1") != "0":
            return SpecReject(
                f"max_model_len {ctx} exceeds the context the spec runners fit in DRAM at B={B} ({lim}). beyond that serve with plain decode (no speculative_config)",
                ks,
            )
        if requested_k < 1:
            return SpecReject("num_speculative_tokens must be >= 1", ks)
        return SpecPlan(
            effective_k=min(requested_k, max(ks)),
            lanes_per_request=1,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=("argmax_ids",),
            drafter_state="internal",
            supports_narrow_decode=True,
        )

    @classmethod
    def bounded_max_seq_len(cls, max_seq_len, padded_batch):
        env = os.environ.get("DSV41_VLLM_MAX_CTX")
        cap = int(env) if env else min((v for k, v in cls.MAX_CTX_BY_BATCH.items() if padded_batch >= k), default=None)
        if cap is not None and int(max_seq_len) > cap:
            logger.warning(
                f"DSV4.1 vLLM: max_model_len {max_seq_len} > {cap} (the longest context validated for batch {padded_batch}); the model is built for {cap} and longer prompts are rejected"
            )
            return cap
        return int(max_seq_len)

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name="", num_devices=1, tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **kwargs
    ):
        """Token capacity of the model pool: every user may reach max_model_len (the pool is built for exactly that, ``tt.common.default_page_params``). The plugin adds one
        block per user on top. DSV41_VLLM_MAX_TOKENS_ALL_USERS lowers it for admission tests (the model pool is NOT shrunk).
        """
        env = os.environ.get("DSV41_VLLM_MAX_TOKENS_ALL_USERS")
        if env:
            return int(env)
        return int(max_model_len or 65536) * int(max_num_seqs or 1)

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """vLLM asks for [num_blocks, kv_heads, 128, head] per layer. The pool is already allocated by the model (``PagedKVPool``, 128-token pages): hand back inert
        placeholders and keep the shape for validation. The blocks are not addressed (module docstring)."""
        num_blocks, heads, block, head = kv_cache_shape
        if block != VS.PAGE_TOKENS:
            raise ValueError(
                f"the DSV4.1 paged pool uses {VS.PAGE_TOKENS}-token pages; vLLM block_size is {block} (set block_size=128)"
            )
        need = -(-(self.max_seq_len * self.max_num_seqs) // VS.PAGE_TOKENS)
        if num_blocks < min(need, -(-self.max_seq_len // VS.PAGE_TOKENS)):
            raise ValueError(f"vLLM allocated only {num_blocks} blocks, fewer than one request of max_model_len needs")
        logger.info(
            f"DSV4.1 vLLM: kv_cache_shape {tuple(kv_cache_shape)} x {num_layers} layers is accounting only; the model pool "
            f"({self.m.num_pages} pages/mesh row, {self.m.pool.dtype}) was built at load time"
        )
        self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in range(num_layers)]
        return self.kv_cache

    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the TT plugin prefill_forward/decode_forward interface")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use the TT plugin prefill_forward/decode_forward interface")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("The DSV4.1 generator owns the LM head and the (greedy) sampling")

    def init_vision(self, hf_config):
        """Image input (DSV41_VISION=1): the device vision tower on the model's mesh / CCL (built BEFORE the warm-up captures any trace: its weights are persistent tensors) and the per-request
        image state. ``DSV41Vision.warmup`` compiles the tower's programs for every padded image length."""
        from .upstream.flash.tt.vision import DSV41Vision
        from .upstream.flash.tt.vision_args import vision_args_of
        from .upstream.flash.tt.vision_state import VisionBook

        if not self.interleave:
            raise ValueError("image input needs the interleaved prefill (DSV41_VLLM_INTERLEAVE=1, the default)")
        va = vision_args_of(hf_config)
        if getattr(self.m, "apc", None) is not None:
            self.m.apc.image_token_id = va.image_token_id  # prompts with image placeholder tokens never use / feed the prefix cache (the key would have to cover the pixels)
        if self.paged is not None:
            self.paged.image_token_id = (
                va.image_token_id
            )  # image prompts never take part in the paged cache (host snapshot path)
        t0 = time.perf_counter()
        # The tower uses the MODEL's CCL manager. A second ``CCLManager`` created now (after the model's persistent L1 buffers) puts its global semaphores in the middle of L1 (1.51 MB; the
        # model's sit right under the L1_SMALL region at 1.556 MB) where they get overwritten: its all-reduces return corrupted data (the replicas of a mesh row differ, errors up to 14), so the
        # tower's rows varied from run to run and the same image gave different answers. Verified: with the model's manager the replicas agree and the tower is bit-identical run to run.
        self.vision = DSV41Vision(self.m.md, self.m.mc, self.m.ccl, args=va, log=lambda m: logger.info(m))
        self.vbook = VisionBook(self.vision, va.image_token_id)
        self.vision.warmup()  # every program of the tower, so that no request pays a compile
        logger.info(f"DSV4.1 vLLM: image input ON (vision tower built + warmed in {time.perf_counter() - t0:.1f} s)")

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
                from .upstream.flash.tt import pone_wire as _pw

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

    def release_persistent_capture(self):
        """Drain the pending draft read before the worker retires all model graphs."""
        model = getattr(self, "m", None)
        try:
            self._resolve_tail()
        finally:
            # The hook may have been replaced by another service. Detach
            # only this adapter's hook before releasing its page allocator.
            _detach_prefix_hook(self)
            if model is not None:
                model.close_graphs()

    def _free_users_of_row(self, row):
        """model users of mesh row ``row`` that no request occupies (scheduler thread, via the paged index: a user it reserves for a hit)"""
        U = self.U
        for _ in range(3):
            try:
                live = set(self.slots.live)
                break
            except RuntimeError:  # (the model thread changed the set while it was copied)
                continue
        else:
            return []
        free = [p for p in range(row * U, (row + 1) * U) if p not in live]
        if not self.protect_on_sched():
            return free
        return self._protect_free(free, row)

    def protect_on_sched(self):
        """DSV41_PROTECT_PARTIAL as seen by the scheduler thread (the live switch file is read here too)"""
        self.protect = protect_partial_on()
        return getattr(self, "protect", False)

    def _in_progress_users(self):
        """users whose prompt is in progress with an INTACT carried state (their prefill slot holds it): the model's ``pf_resume`` equals the recorded end and the last piece did not end the prompt"""
        resume = self.m.__dict__.get("pf_resume", {})
        out = set()
        for _ in range(3):
            try:
                for p, (end, _t) in tuple(self.inprog.users.items()):
                    if p not in self.pf_done and resume.get(p) == end:
                        out.add(p)
                return out
            except RuntimeError:
                out.clear()
        return out

    def _full_rows(self, extra=()):
        """mesh rows whose ``Up`` prefill slots all hold a prompt in progress (``extra``: users that will hold one in the current call): a NEW prompt (or a hit) placed there evicts one of them"""
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        if not (U and Up and Up < U):
            return set()
        cnt = {}
        for p in self._in_progress_users() | set(extra):
            cnt[p // U] = cnt.get(p // U, 0) + 1
        return {r for r, c in cnt.items() if c >= Up}

    def _protect_free(self, free, row):
        """free users of ``row`` that may take a NEW prompt without evicting a prompt in progress: none when the row's prefill slots are all taken (the scheduler's home-row hold / busy-row loss then
        applies to a prefix hit on that row); users already reserved for a hit take a slot each"""
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        if not (U and Up and Up < U) or self.paged is None:
            return free
        taken = len({p for p in self._in_progress_users() if p // U == row})
        reserved = [p for p in self.paged.idx.reserved_all() if p // U == row]
        left = Up - taken - len([p for p in reserved if p not in self._in_progress_users()])
        res_free = [p for p in free if p in reserved]
        return res_free + [p for p in free if p not in reserved][: max(left, 0)]

    def _gen_for(self, p):
        """torch generator of model user p: the request's own (seeded) one, else the server-wide one."""
        return self.gens.get(p, self.rng)

    @staticmethod
    def _mm_row(mm, i):
        """(patches [n, 588], grids [n_images, 3]) of the images of prefill row ``i`` from the plugin's multimodal kwargs (per row: a list with one tensor per image, or None; vLLM attaches
        empty placeholders to text requests), (None, None) without images."""
        pv, gr = (mm or {}).get("pixel_values"), (mm or {}).get("image_grid_thw")
        if not pv or i >= len(pv) or pv[i] is None or gr is None or gr[i] is None:
            return None, None
        pairs = [(a, b) for a, b in zip(pv[i], gr[i]) if a is not None and getattr(a, "numel", lambda: 0)() > 0]
        if not pairs:
            return None, None
        return torch.cat([a for a, _ in pairs]), torch.stack([torch.as_tensor(b).reshape(3) for _, b in pairs])

    @staticmethod
    def _mm_spans(mm, i):
        """[(offset, length, identifier)] of the image placeholders of prefill row ``i`` (plugin kwargs ``mm_placeholder_offsets`` / ``_lengths`` / ``mm_identifiers``); [] for a text request."""
        off, ln = (mm or {}).get("mm_placeholder_offsets"), (mm or {}).get("mm_placeholder_lengths")
        ids = (mm or {}).get("mm_identifiers")
        if not off or i >= len(off) or not off[i] or ln is None or i >= len(ln) or not ln[i]:
            return []
        idr = ids[i] if ids and i < len(ids) and ids[i] else [None] * len(off[i])
        return [(int(o), int(l), x) for o, l, x in zip(off[i], ln[i], idr) if o is not None and l is not None]

    @staticmethod
    def _mm_salt(mm, i):
        """the request's cache_salt of prefill row ``i`` (plugin kwarg ``mm_cache_salt``: one entry per item), or None."""
        v = (mm or {}).get("mm_cache_salt")
        if not v or i >= len(v) or not v[i]:
            return None
        return next((x for x in v[i] if x), None)

    def prefill_row_capacity(self):
        """Prompts the mesh rows can still take into prefill right now: rows without an in-progress prompt that have a free user. None when the row-aware placement is off (the plugin's
        scheduler then keeps its static cap)."""
        if self.pp is not None:  # SP4 uses one shared slot across all TP8 groups.
            return self.pp.capacity().rows_free
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        if not (self.row_aware and U and Up and Up < U):
            return None
        if not self.final_seen:  # (without the plugin's prefill_final flags a finished prompt cannot be told from one in progress: no limit rather than a wrong one)
            return None
        busy = self._busy_rows()
        free_rows = {p // U for p in range(self.B) if p not in self.slots.live}
        return len(free_rows - busy)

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
        """Prefill N new requests. tokens [N, L] right padded, prompt_lens [N], empty_slots [N] (logical slots; default: the lowest free ones).
        (DSV41_HOSTOPT_WARM: the pinned round thread and its idle spinner are released for the duration of a prefill call; the next round re-arms them)
        Returns the first generated tokens [N] (int32, greedy on device) when ``sampling_params`` is given, else fp32 logits [N, 1, vocab] for host sampling.
        """
        if AS.TL:
            AS.tl_mark("pf_enter")
        if AS.ON:
            AS.flush_must(
                self._admit_sync
            )  # (a pre-bind queued at the step before binds ahead of this step's pieces, as it would have before that step's forward)
        hostopt.PF.bump()
        self._resolve_tail()
        if host1.GC.active:
            host1.GC.set_phase("other")
            host1.GC.guard()
        if hostopt.ACTIVE["WARM"]:
            hostopt.warm_stop()
        if kwargs.get("page_tables_per_layer") is not None:
            raise ValueError("hybrid per-layer page tables are not used by DeepSeek-V4.1-Flash")
        N = int(tokens.shape[0])
        lens = (
            [int(x) for x in (prompt_lens.tolist() if hasattr(prompt_lens, "tolist") else prompt_lens)]
            if prompt_lens is not None
            else [int(tokens.shape[1])] * N
        )
        device_sampling = sampling_params is not None
        if device_sampling:
            if VS.wants_logprobs(sampling_params):
                raise ValueError(
                    "logprobs are not supported by the DSV4.1 adapter (no on-device logprobs); request without logprobs"
                )
            if not VS.sampling_wants_greedy(sampling_params) and (
                not self.interleave or getattr((self.spec or self.m), "samp", None) is None
            ):
                raise ValueError(
                    "temperature > 0 with device sampling needs the interleaved prefill and the in-trace sampler (DSV41_INTRACE_SAMPLE=1, the default); max_device_top_k=1 selects host sampling otherwise"
                )
        if max(lens) + 1 > self.max_seq_len:
            raise ValueError(f"prompt of {max(lens)} tokens does not fit max_model_len {self.max_seq_len}")
        mm = {
            k: kwargs.get(k)
            for k in (
                "pixel_values",
                "image_grid_thw",
                "mm_cache_salt",
                "mm_placeholder_offsets",
                "mm_placeholder_lengths",
                "mm_identifiers",
            )
        }
        if self.pp is not None:
            return service_prefill.prefill_forward(
                self,
                tokens,
                lens,
                empty_slots,
                start_pos,
                device_sampling,
                sampling_params,
                mm,
                kwargs.get("prefill_final"),
                kwargs.get("prefill_total"),
                kwargs.get("request_ids"),
            )
        if self.interleave:
            return self._prefill_interleaved(
                tokens,
                lens,
                empty_slots,
                start_pos,
                device_sampling,
                enable_trace,
                sampling_params,
                mm=mm,
                prefill_final=kwargs.get("prefill_final"),
                prefill_total=kwargs.get("prefill_total"),
                request_ids=kwargs.get("request_ids"),
            )
        if any(self._mm_row(mm, i)[0] is not None for i in range(N)):
            raise ValueError("image input needs the interleaved prefill (DSV41_VLLM_INTERLEAVE=1)")
        if start_pos is not None and any(
            int(x) != 0 for x in (start_pos.tolist() if hasattr(start_pos, "tolist") else start_pos)
        ):
            raise ValueError(
                "prefill with a start position (chunked prefill / prefix caching) needs DSV41_VLLM_INTERLEAVE=1"
            )
        if empty_slots is None:
            used = {self.slots.phys[s] for s in range(self.max_num_seqs) if self.slots.phys[s] in self.slots.live}
            free = [s for s in range(self.max_num_seqs) if self.slots.phys[s] not in used]
            if len(free) < N:
                raise RuntimeError(f"{N} prefills but only {len(free)} free slots")
            empty_slots = free[:N]
        empty_slots = [int(s) for s in empty_slots]
        t0 = time.perf_counter()
        if (
            self.spec_buckets or self.spec_bucket_sets
        ):  # lowest in-row index first: the live set stays inside the smallest verify bucket
            load, phys_new = {}, []
            for s_ in empty_slots:
                phys_new.append(self.slots.claim_packed(int(s_), load, self.U))
            load.clear()
        else:
            phys_new = self.slots.claim(empty_slots)
        live_other = sorted(self.slots.live - set(phys_new))
        live_other = [p for p in live_other if int(self.book.n[p]) > 0]
        # shared index-key slabs: re-prefill the live users too (module docstring). With speculative decoding ALWAYS: the drafter is seeded from a prefill hand-off state of every row
        refill = bool(live_other) and (self.m.use_indexer or self.spec is not None)
        ctx = {p: self.book.context(p) for p in live_other} if refill else None
        toks_B, lens_B, active_B, index_of = VS.build_prefill_batch(self.B, phys_new, tokens.reshape(N, -1), lens, ctx)
        S = int(lens_B.max())
        chunk = self._chunk(S)
        s_pad = VS.s_pad_bucket(S, chunk, self.s_pad_policy)
        want_logits = not device_sampling
        self.m.release_trace()  # decode trace: recaptured by the next decode step
        if self.spec is not None:
            self.spec.release()  # spec trace(s): a prefill replay (or its allocations) must not clobber it; re-captured by the seeding below
            for b_ in self._bucket_runners():
                b_.release()
        self._first_decode_after_prefill = True
        logger.info(
            f"DSV4.1 prefill: {N} new request(s) in slots {empty_slots} (users {phys_new}), lens max {S}, chunk {chunk}, S_pad {s_pad}, "
            f"{'re-prefill of ' + str(len(live_other)) + ' live users, ' if refill else ''}{'host sampling' if want_logits else 'device sampling'}"
        )
        first, logits = self.m.prefill_forward(
            toks_B,
            lens_B,
            chunk=chunk,
            max_new_tokens=0,
            want_logits=want_logits,
            enable_trace=bool(enable_trace),
            s_pad_max=s_pad,
            active=active_B,
        )
        for i, p in enumerate(phys_new):
            self.book.set_prompt(p, tokens[i, : lens[i]].reshape(-1))
        if self.spec is not None:
            self._spec_seed(toks_B, lens_B, active_B, first)
        rows = torch.tensor(phys_new, dtype=torch.long)
        self.timing["prefill"] = time.perf_counter() - t0
        self._calls["prefill"] += 1
        logger.info(f"DSV4.1 prefill done in {self.timing['prefill']:.2f} s (model: {self.m.timing})")
        if device_sampling:
            return first[rows].to(torch.int32).reshape(N)
        return logits[rows].float().reshape(N, 1, -1)

    def _apc_dec_poll(self, ps):
        """DSV41_APC_DECODE=1: tell the prefix cache how far each stepped user has got (halo capture when a chunk multiple was crossed)"""
        apc = getattr(self.m, "apc", None)
        if apc is None or not apc.decode:
            return
        for p in ps:
            apc.decode_poll(int(p), int(self.book.n[int(p)]))

    def _flush_keys(self, why):
        fl = getattr(self.m, "flush_key_exports", None)  # (a model without the lazy key hand-off has nothing pending)
        if fl is not None:
            fl(why=why)

    def decode_forward(self, tokens, start_pos, *args, **kwargs):
        transfer = (
            kwargs.get("spec_mode") == "argmax_ids"
            and self.m.ac4k_verify is not None
            and getattr(self, "_tail_pending", None) is not None
            and getattr(self, "_lazy_offer", None)
        )
        if not transfer:
            self._prepare_decode(tokens, start_pos, args, kwargs)
        # A confirmed device offer stays pending until its active slots are known.
        self._flush_keys("decode")
        if not transfer and AS.TL:
            AS.tl_mark("dec_enter")
        plain_step = (
            self.spec is not None and kwargs.get("spec_mode") is None and kwargs.get("num_valid_drafts") is None
        )
        if plain_step:
            out = self._fresh_rows_via_spec(tokens, start_pos, args, kwargs)
            if out is not None:
                if AS.ON:
                    AS.flush_must(self._admit_sync)
                return out
        out = self._decode_forward_impl(tokens, start_pos, *args, **kwargs)
        if plain_step:
            # a draftless ordinary step advanced the model but not the drafter: the stepped rows are reseeded when the plugin asks for their next drafts (propose_draft_tokens)
            for i in range(int(tokens.shape[0])):
                if int(start_pos[i]) < 0:
                    continue
                p = self.slots.physical(i)
                self.spec_has[p] = False
                self.spec_last[p] = int(out[i, 0]) if out.dim() == 2 and out.dtype in (torch.int32, torch.int64) else -1
        if not transfer and AS.ON:
            AS.flush_must(
                self._admit_sync
            )  # (a pre-bind this step's round did not run: before the rebuild pieces, as without the shadow)
        if not transfer and AS.TL and "pf_exit" in AS._TL:
            AS.tl_mark("dec_exit")
            m = AS.tl_take()
            logger.info(
                f"DSV4.1 ADMIT_TL model {json.dumps({k: round(v, 6) for k, v in m.items()}, separators=(',', ':'))}"
            )
        # pone (store lever 4): a deferred rebuild's next pieces between D's replays (no-op without one)
        if getattr(self, "pp", None) is not None:
            self.pp.rebuild_tick()
        return out

    def _prepare_decode(self, tokens, start_pos, args, kwargs):
        """Start the next bucket's input work while a proposal is still in flight."""
        can_prefeed = (
            getattr(self, "_tail_pending", None) is not None
            and not args
            and kwargs.get("num_valid_drafts") is not None
            and kwargs.get("slot_remap") is None
            and self.spec is not None
        )
        prefeed = can_prefeed and HLP.on("PREFEED")
        if can_prefeed and (prefeed or HLP.on("PREWAIT")):
            HLP.prewait_ensure(self, tokens, start_pos)
        plan = None
        if prefeed:
            ks, klag, t_pf = None, False, time.perf_counter()
            if HLP.on("KLAG") and getattr(self, "_lazy_offer", None) is not None and self.spec_adapt is not None:
                ks, klag = [self._klag_choose()], True
            elif (
                os.environ.get("DSV41_HOSTLOOP_PREFEED_KS", "last") == "last"
                and getattr(self, "_pf_last_k", None) is not None
            ):
                ks = [
                    self._pf_last_k
                ]  # (the k of the last choice: the rule's hysteresis keeps it most rounds; another k -> stock path)
            plan = self._prefeed_plan(tokens, start_pos, kwargs, ks=ks) if (klag or self._pf_go()) else None
            if plan is not None:
                c = 1e3 * (time.perf_counter() - t_pf)
                self._pf_cost_ema = (
                    c if getattr(self, "_pf_cost_ema", None) is None else 0.8 * self._pf_cost_ema + 0.2 * c
                )
            if plan is not None and klag and not self.m.__dict__.get("_kx_pending"):
                # KLAG: k is known, so part 0 goes now, behind the drafter (no key hand-off pending that must precede it)
                blk = plan[ks[0]]
                blk["started"] = blk["runner"].pf_start(blk["base"], blk["cfg"] is not None, allow_tail=True)
        self._resolve_tail()
        if getattr(self, "_lazy_kk", None) is not None:
            self._pf_last_k = self._lazy_kk
        if plan is not None:
            blk = plan.get(getattr(self, "_lazy_kk", None))
            if blk is not None:
                self._pf_ready = blk
            else:
                self.spec_stats["prefeed_miss"] = self.spec_stats.get("prefeed_miss", 0) + 1

    def _decode_forward_impl(
        self,
        tokens,
        start_pos,
        page_table=None,
        kv_cache=None,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        slot_remap=None,
        **kwargs,
    ):
        """One decode step of the running requests. tokens [W, 1] (W = the plugin's padded width), start_pos [W] (position of the fed token, -1 = padding row),
        slot_remap [max_num_seqs] optional permutation of the logical slots. Returns the next tokens [W, 1] (int32, greedy on device) when ``sampling_params`` is
        given, else the fp32 logits [W, 1, vocab] of the step (host sampling)."""
        device_sampling = sampling_params is not None
        if kwargs.get("spec_mode") is not None or kwargs.get("num_valid_drafts") is not None:
            if self.spec is None:
                raise ValueError(
                    "a speculative verify call arrived but the server runs plain decode (no speculative_config)"
                )
            return self._spec_verify(
                tokens, start_pos, slot_remap=slot_remap, sampling_params=sampling_params, **kwargs
            )
        # an ordinary [B, 1] decode step in a speculative launch (the plugin's narrow decode: no row carries a draft): the plain decode path below, through the plain decode traces
        if slot_remap is not None:
            self.slots.apply_remap(slot_remap)
        W = int(tokens.shape[0])
        if self.compact:
            self._maybe_compact()
        parked = self.inprog.parked() if self.interleave else None
        Ub, phys = self.U, None
        if self.bucketing:
            # every LIVE user (decoding, or prefilled and parked) must be inside the bucket: a step also rewrites the padding rows of the compressor state tile
            Ub = VS.pick_bucket(self.slots.users_needed(self.U, extra=(parked or {}).keys()), self.bucket_users)
        if Ub < self.U:
            tok_B, pos_B, rows, phys = VS.build_decode_inputs_bucket(
                self.U, Ub, self.slots, tokens, start_pos, parked=parked, filler=self.m.decode_filler()
            )
            rows_p = [(i, int(phys[r]), pos) for i, r, pos in rows]  # (logical row, model user, position)
        else:
            tok_B, pos_B, rows = VS.build_decode_inputs(self.B, self.slots, tokens, start_pos, parked=parked)
            rows_p = rows
        for _, p, _ in rows_p:
            self.inprog.drop(p)  # decoding now
        if device_sampling:
            if VS.wants_logprobs(sampling_params, [i for i, _, _ in rows]):
                raise ValueError(
                    "logprobs are not supported by the DSV4.1 adapter (no on-device logprobs); request without logprobs"
                )
            if (
                not VS.sampling_wants_greedy(sampling_params, [i for i, _, _ in rows])
                and getattr(self.m, "samp", None) is None
            ):
                raise ValueError(
                    "temperature > 0 needs the in-trace sampler (DSV41_INTRACE_SAMPLE=1, the default); max_device_top_k=1 selects host sampling otherwise"
                )
        if not rows:
            return (
                torch.zeros(W, 1, dtype=torch.int32) if device_sampling else torch.zeros(W, 1, self.m.args.vocab_size)
            )
        for i, p, pos in rows_p:
            if pos >= self.m.max_ctx:
                raise ValueError(f"position {pos} reaches the model context {self.m.max_ctx}")
            if (
                p not in self.slots.live
            ):  # a request decoded without a prefill in this process (plugin restarted its slots): nothing to read
                raise RuntimeError(f"decode of logical slot {i} (user {p}) that was never prefilled")
        t0 = time.perf_counter()
        self.m.admit_idle_users()  # idle / released users own no pages: pool.ensure would fail (KeyError) stepping all B users
        t_in = time.perf_counter()
        samp_args = self._plain_sample_args(sampling_params, W, rows, rows_p, tok_B.numel())
        if phys is None:
            out = self.m.decode_forward(
                tok_B, pos_B, enable_trace=bool(enable_trace), reload_inputs=True, samp=samp_args
            )
            for i, p, pos in rows_p:
                self.book.note_fed(p, pos, int(tok_B[p]))
        else:
            out = self.m.decode_forward_bucket(Ub, tok_B, pos_B, phys, enable_trace=bool(enable_trace), samp=samp_args)
            for (i, r, pos), (_, p, _) in zip(rows, rows_p):
                self.book.note_fed(p, pos, int(tok_B[r]))
        self._apc_dec_poll([p for _, p, _ in rows_p])
        self.bucket_calls[Ub] = self.bucket_calls.get(Ub, 0) + 1
        self.timing["decode"] = time.perf_counter() - t0
        self._calls["decode"] += 1
        t_out = time.perf_counter()
        if self.__dict__.pop(
            "_first_decode_after_prefill", False
        ):  # includes the decode trace re-capture (released before every prefill)
            logger.info(
                f"DSV4.1 first decode after prefill: {t_out - t_in:.2f} s (trace re-capture included; model: { {k: round(v * 1e3, 1) for k, v in self.m.timing.items() if k.startswith('decode')} } ms)"
            )
        else:
            self._decode_stats(t_in, t_out, Ub)
        if device_sampling:  # greedy and sampled rows alike were drawn inside the trace
            return VS.scatter_rows(out.reshape(-1, 1).to(torch.int32), rows, W)
        logits = (
            self.m.read_logits_bucket(Ub).float() if self.bucketing else self.m.read_logits().float()
        )  # [B', vocab] host
        return VS.scatter_rows(logits.reshape(logits.shape[0], 1, -1), rows, W)

    def _plain_sample_args(self, sampling_params, W, rows, rows_p, nrows):
        """Per-row sampling parameters of a plain decode step for the in-trace sampler (``DSV41DeviceSampler.set_params``): (1 / temperature, top_k, top_p, u, greedy) over the ``nrows`` rows of the
        step's batch (row index = ``idx`` of ``rows``), ``u`` the uniform draw of the request's own generator (seeded requests keep their stream whatever slot / bucket they run in; the others
        share the server generator). None when every row of the step is greedy: the step then replays the step trace only (the sampler is its own trace, replayed after it by a step with
        sampled rows; its greedy rows are the exact argmax).
        """
        if sampling_params is None:
            return None
        samp = VS.row_sampling(sampling_params, W)
        if all(VS.row_is_greedy(samp[0][i], samp[1][i]) for i, _, _ in rows):
            return None
        from .service.sampling import sampling_rows

        temps, ks, ps = [0.0] * nrows, [0] * nrows, [1.0] * nrows
        gens = [self.rng] * nrows
        for (i, idx, _), (_, p, _) in zip(rows, rows_p):
            temps[idx], ks[idx], ps[idx], gens[idx] = samp[0][i], samp[1][i], samp[2][i], self._gen_for(p)
        self.sample_stats["rows"] += sum(1 for t in temps if float(t) > 0.0)
        return sampling_rows(temps, ks, ps, gens, nrows)

    def _maybe_compact(self):
        """Move stragglers into the lowest free users when the live set fits a smaller decode bucket (see ``compact``). At most one user per mesh row per call."""
        U, slots = self.U, self.slots
        parked = set(self.inprog.parked())
        live = sorted(slots.live)
        need = VS.pick_bucket(slots.users_needed(U, extra=parked), self.bucket_users)
        want = VS.pick_bucket(-(-max(len(live), 1) // VS.MESH_ROWS), self.bucket_users)
        if need <= want:
            self._compact_wait = 0
            return
        self._compact_wait += 1
        if self._compact_wait < self.compact_steps:
            return
        movers = [p for p in live if p % U >= want and p not in parked and 0 < int(self.book.n[p]) <= self.compact_ctx]
        done_rows = set()
        chunk = self._interleave_chunk()
        for p in movers:
            if p // U in done_rows:
                continue
            free = [q for q in range(self.B) if q not in slots.live and q % U < want]
            if not free:
                break
            live_row = {}
            for q in slots.live:
                live_row[q // U] = live_row.get(q // U, 0) + 1
            q = min(free, key=lambda x: (x % U, live_row.get(x // U, 0), x))
            ctx = self.book.context(p).clone()
            n = int(ctx.numel())
            t0 = time.perf_counter()
            self.m.prefill_interleaved([(q, ctx, 0, n)], chunk, s_pad_max=self.s_pad_cur, want_logits=False)
            j = slots.phys.index(p)
            slots.live.add(q)
            slots.bind(j, q)  # logical slot j now maps to the new user (the slot that mapped to q gets p)
            slots.live.discard(p)
            self.book.set_prompt(q, ctx)
            self.book.clear(p)
            self.m.release_user(p)
            self.inprog.drop(q)
            self.compact_moves += 1
            done_rows.add(p // U)
            logger.info(
                f"DSV4.1 compaction: user {p} (in-row {p % U}) -> user {q} (in-row {q % U}) by re-prefill of {n} tokens in {time.perf_counter() - t0:.2f} s; live {len(slots.live)}, bucket users {need} -> {want}"
            )
        self._compact_wait = 0

    def _decode_stats(self, t_in, t_out, bucket=None):
        """Every DSV41_VLLM_STATS_EVERY (default 256) decode calls log the mean adapter time per call (host prep + device step + read, ``model:`` breakdown) next to the mean wall time
        BETWEEN calls (plugin scheduling / sampling / output processing), to separate device time from serving overhead.
        """
        st = self.__dict__.setdefault("_dstat", {"n": 0, "in": 0.0, "gap": 0.0, "last_out": None, "gn": 0})
        st["n"] += 1
        st["in"] += t_out - t_in
        if st["last_out"] is not None and t_in - st["last_out"] < 2.0:  # skip idle gaps (no running request)
            st["gap"] += t_in - st["last_out"]
            st["gn"] += 1
        st["last_out"] = t_out
        every = int(os.environ.get("DSV41_VLLM_STATS_EVERY", "256"))
        if every > 0 and st["n"] % every == 0:
            n, gn = st["n"], max(st["gn"], 1)
            logger.info(
                f"DSV4.1 decode stats over {n} calls (bucket B'={4 * (bucket or self.U)}, calls per bucket {dict(self.bucket_calls)}, sampled rows {self.sample_stats['rows']}): in-adapter {1e3 * st['in'] / n:.1f} ms/call, between-calls (plugin/scheduler/sampling) {1e3 * st['gap'] / gn:.1f} ms/call, "
                f"last model timing { {k: round(v * 1e3, 1) for k, v in self.m.timing.items() if k.startswith('decode')} }"
            )
            st.update(n=0, **{"in": 0.0, "gap": 0.0, "gn": 0})

    def reset_prefix_cache(self):
        """The plugin forwards vLLM's reset_prefix_cache: drop every snapshot of the model."""
        if hasattr(self.m, "reset_prefix_cache"):
            self.m.reset_prefix_cache()

    def _admit_sync(self):
        """DSV41_ADMIT_SHADOW_ORDERED: the device sync in front of a queued pre-bind (admit_shadow.flush_must)"""
        import ttnn

        md = getattr(getattr(self, "spec", None), "md", None) or getattr(getattr(self, "m", None), "md", None)
        if md is not None:
            ttnn.synchronize_device(md)

    def pone_prebind(self, rid, user, hit, total):
        """pone (store lever 4 pre-bind; sched's plugin runner hand_prebinds, before the forward): service.prefill.prebind_hook.
        DSV41_ADMIT_SHADOW=1: queued instead, and run in this step's decode round after its traces are enqueued (admit_shadow); a step
        without a round runs it at the end of its forward, a prefill forward before anything else."""
        if AS.Q is not None and AS.shadow_prebind_on():
            AS.Q.add(
                ("prebind", rid),
                "prebind",
                lambda: service_prefill.prebind_hook(self, rid, user, hit, total),
                must=True,
            )
            return None
        return service_prefill.prebind_hook(self, rid, user, hit, total)

    def pone_prebind_cancel(self, rid, why="cancel"):
        """pone (pre-bind cancel from the plugin's runner, model thread): service.prefill.prebind_cancel. A pre-bind still queued
        (DSV41_ADMIT_SHADOW) never bound anything: it is dropped."""
        if AS.Q is not None and AS.Q.drop(("prebind", rid)):
            return False
        return service_prefill.prebind_cancel(self, rid, why)

    def release_request(self, slot):
        """The plugin finished / preempted the request of logical ``slot``: free its pages (the model user is reused by the next prefill into that slot)."""
        hostopt.PF.bump()  # (DSV41_HOSTOPT_PREFETCH: a prefetched feed of the old live set is stale)
        self._resolve_tail()
        if host1.GC.active:
            host1.GC.guard()
        p = self.slots.release(int(slot))
        if p is not None:
            # pone: P's host plan of the user goes (finish / abort / preempt); pages + APC binding below
            if self.pp is not None:
                self.pp.abort(p)
            apc = getattr(self.m, "apc", None)
            if (
                apc is not None and apc.decode
            ):  # DSV41_APC_DECODE=1: snapshot of the decode state before its pages are released
                apc.decode_finish(p, self.book.context(p))
            if hasattr(self.m, "release_user"):
                self.m.release_user(
                    p
                )  # frees the pages, keeps the user admitted with one page (the decode loop grows the pages of every user)
            else:
                self.m.pool.release(p)
            self.book.clear(p)
            if self.vbook is not None:
                self.vbook.drop(p)
            self.gens.pop(p, None)
            if self.spec is not None:
                self.spec_has[p] = False
            self.inprog.drop(p)
            self.pf_done.discard(p)
            if self.pp is not None:
                service_prefill.idle_check_after_release(
                    self
                )  # (pone, DSV41_PONE_IDLE_CHECK=1: the APC idle check when no request holds a model user)

    def warmup_model_prefill(self, kv_cache=None, enable_trace=True, *args, **kwargs):
        """No-op: the prefill trace is keyed by the (chunk, S_pad) of the first prompt and cannot be captured without one. The first request compiles and captures
        it (``DSV41_VLLM_WARMUP_ISL=<tokens>`` runs one synthetic prefill + decode at load time instead, see ``warmup_model_decode``).
        """
        return

    def warmup_model_decode(self, *args, **kwargs):
        """Optional synthetic warm-up (DSV41_VLLM_WARMUP_ISL tokens, one request): compiles the prefill chunk programs and the decode trace before the first request.
        Skipped by default: with the ISL unknown it would capture a prefill trace for the wrong S_pad."""
        isl = int(os.environ.get("DSV41_VLLM_WARMUP_ISL", "0"))
        if self._warm or isl <= 0 or not kwargs.get("enable_trace", True) or self.spec is not None:
            return
        self._warm = True
        t0 = time.perf_counter()
        sp = type("SP", (), {"temperature": [0.0], "top_k": [1], "enable_log_probs": [False]})()
        toks = torch.randint(1000, 100000, (1, isl), dtype=torch.int32)
        first = self.prefill_forward(toks, prompt_lens=[isl], empty_slots=[0], enable_trace=True, sampling_params=sp)
        self.decode_forward(first.reshape(1, 1), torch.tensor([isl]), sampling_params=sp, enable_trace=True)
        self.release_request(0)
        logger.info(f"DSV4.1 vLLM warm-up (ISL {isl}) took {time.perf_counter() - t0:.1f} s")
