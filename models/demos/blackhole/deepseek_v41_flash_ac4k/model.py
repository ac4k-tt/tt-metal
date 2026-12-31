# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import functools
import gc
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import ttnn
from .upstream.flash.reference import ref_layer as R
from .upstream.flash.tt import pf_up1 as PU1
from .upstream.flash.tt import prefill_paged as PGM
from .upstream.flash.tt import prefill_single as PSG
from .upstream.flash.tt import slot_buckets as SB
from .upstream.flash.tt import uni_policy
from .upstream.flash.tt.decoder import DSV41Decoder
from .upstream.flash.tt.device_head import DSV41DeviceHead
from .upstream.flash.tt.dsv41_model import GATE_CUTOFFS, UNI_LAYERS, DSV41StepState_paged, PagedRuntime
from .upstream.flash.tt.engram import HostEngramRows, start_load_ram_background
from .upstream.flash.tt.engram_ragged import RaggedNgramHash
from .upstream.flash.tt.moe_weights import _Shards
from .upstream.flash.tt.paged_ops import PAGE_TOKENS, PagedKVPool
from .upstream.flash.tt.prefill_handoff import PagedStateSink
from .upstream.flash.tt.prefill_model import T
from .upstream.flash.tt.prefill_taps import PrefillTaps, taps_possible

from .config import VERIFY_BATCHES, VERIFY_UNUSED_COPY_FLAGS, profile
from .device_head import DSV41DeviceEmbedding
from .engram import DSV41DeviceEngram
from .layer import DSV41Layer
from .loader import load_layer
from .decode import DSV41DecodeChain
from .paged_attention import DSV41PagedAttention, DSV41PagedCompressedAttention
from .prefill.attention import DSV41PrefillAttention
from .prefill.handoff import GenPrefillModel
from .prefill.layer import DSV41PrefillLayer, DSV41PrefillMoE
from .resources import ModelState, ModelWeights, Workspace


class Ac4kModel(PagedRuntime):
    """The service owner. All forward graphs borrow its device parameters and paged state."""

    def __init__(self, mesh_device, args, max_ctx, num_pages=None, kv_dtype=ttnn.bfloat16, log=print):
        """args: ``DSV41ModelArgs`` (layer ids, users per row). ``max_ctx``: longest context (prompt + generated) of any user. ``num_pages``: pages of
        128 tokens PER MESH ROW shared by the users of that row (default users_per_row * ceil(max_ctx / 128))."""
        self.md, self.log = mesh_device, log
        self._keep = (
            None  # batch independent state that ``reconfigure`` carries over (filled at the end of every build)
        )
        self._build(args, max_ctx, num_pages, kv_dtype)
        if os.environ.get("DSV41_RFL_AGPUSH", "0") == "1":
            # (the push-gather's shared semaphores right after the persistent decode buffers, before any eager pass: rf-dram 12-23)
            from .upstream.flash.tt import ag_push as _AGP

            _AGP.prealloc(self.md)

    @staticmethod
    def prefill_only(mesh_device, batch_size, *, apc=True, log=print, retry=None):
        """Build P and its state without allocating Decode, Verify or MTP layers."""
        from .prefill.graph import PrefillOnlyModel

        return PrefillOnlyModel(mesh_device, batch_size, apc=apc, log=log, retry=retry)

    @staticmethod
    def prefill_dp32(
        mesh_device,
        checkpoint,
        cache,
        *,
        capacity=131072,
        log=print,
        engram_cache=None,
        down_return=None,
        expert_layout=None,
        hot_expert_assist=False,
    ):
        """Build a standalone DP32 owner. Pass DownReturnConfig to fuse expert Down and return.

        The default uses separate Down and return with no hot expert migration.
        Set hot_expert_assist=True to stage temporary panels for native weights.
        The model owns one weight layout for the lifetime of the instance.
        A custom expert_layout must pair its expert panels with matching route records.
        Use it as a context manager or close it before shutting down the mesh.
        """
        from .prefill.dp32.model import Dp32Prefill

        return Dp32Prefill(
            mesh_device,
            checkpoint,
            cache,
            capacity=capacity,
            log=log,
            engram_cache=engram_cache,
            down_return=down_return,
            expert_layout=expert_layout,
            hot_expert_assist=hot_expert_assist,
        )

    @property
    def ac4k_verify(self):
        # Preserve the original model-facing name for existing SpecRunner callers.
        return self.verify

    def bind_draft(self, n, max_pos):
        from .draft.graph import Ac4kDraft

        if self.draft is None:
            self.draft = Ac4kDraft(self)
        return self.draft.bind(n, max_pos)

    def compile_prefill(self, cap, *, restart, retry):
        """Install one graph and its driver after all shared weights and caches are ready."""
        from .prefill.graph import Ac4kPrefill

        if self.prefill is not None:
            raise RuntimeError("A Prefill graph is already bound to this model")
        graph = Ac4kPrefill(self)
        with graph.startup():
            driver = graph.compile(cap, restart=restart, retry=retry)
        self.prefill = graph
        return driver

    def compile_verify(self):
        if self.verify is not None and not self.verify.compiled:
            tables = self.weights.engram_tables
            tables.load(self.host_rows)
            self.log(f"Verify Engram device table rows per chip: {tables.strides}")
            self.state.pool.sync_page_table()
            self.verify.compile()

    def compile_spec(self, spec, base):
        self.compile_verify()
        self.draft.compile(spec, base)

    def close_graphs(self):
        """Release captured consumers before their shared model storage or the caller's mesh."""
        from .upstream.flash.tt import host1

        try:
            if self.prefill is None and self.draft is None and self.verify is None:
                return
            ttnn.synchronize_device(self.md)
            self.release_trace()  # The release may also have captured its plain Decode fallback.
            if self.draft is not None:
                self.draft.close()
                self.draft = None
            if self.verify is not None:
                self.verify.close()
                self.verify = None
            if self.prefill is not None:
                self.prefill.close()
                self.prefill = None
        finally:
            host1.GC.release(self)

    def prefill_expert_weights(self, layer):
        """Borrow the Decode tensors without constructing the chunked prefill model."""
        from .galaxy_topology import ac4k_prefill_enabled

        if not ac4k_prefill_enabled():
            raise ValueError("Sharing P-only expert weights requires the sp4-prefill profile")
        return self.weights.experts(layer)

    def _build(self, args, max_ctx, num_pages, kv_dtype):
        """Everything of the model: the batch independent weights (attention / shared / mHC / norms, routed experts, embedding, head, Engram device
        weights + host tables) and the state that depends on the users per row ``U`` / ``max_ctx`` (KV pool, page tables, rings, per-user buffers, MoE
        dispatch buffers, prefill model, ...). With ``self._keep`` set (``reconfigure``) the weights that do not depend on them are reused.
        """
        mesh_device, log = self.md, self.log
        keep = self._keep
        self.args, self.kv_dtype = args, kv_dtype
        self.rows, self.cols = tuple(mesh_device.shape)
        self.U = args.users_per_row
        from .galaxy_topology import ep4_etp8_enabled

        ep4 = ep4_etp8_enabled()
        self.uni = uni_policy.decide(
            mesh_device, self.U, log
        )  # unified prefill MoE (+ ring weights) on, or the logged fallback
        if ep4 and (
            not self.uni
            or not uni_policy.ring_requested()
            or os.environ.get("DSV41_UNI_EXPERT", "unified") != "unified"
        ):
            raise ValueError("EP4 prefill requires the unified MoE using the decode weights in place")
        self.B = self.rows * self.U
        # users per mesh row of the PREFILL trace (= the decode's by default; fewer: interleaved prefill of a few users per row at a time, see INTERLEAVE_NOTES.md)
        self.Up = int(os.environ.get("DSV41_PREFILL_UP", str(self.U)))
        assert 1 <= self.Up <= self.U, f"DSV41_PREFILL_UP={self.Up} must be in 1..{self.U}"
        self.max_ctx = max_ctx
        from .upstream.flash.tt import moe_overlap

        moe_overlap.configure(self.B, max_ctx)
        self.layer_ids = list(args.layer_ids)
        verify_enabled = os.environ.get("DSV41_AC4K_VERIFY") == "1"
        self.verify = self.draft = self.prefill = None
        projection_buffers = None
        if verify_enabled and profile().adaptive_prefill:
            from .prefill.shared import ProjectionBuffers

            projection_buffers = ProjectionBuffers(mesh_device)
        self.workspace = Workspace(self.U, verify_enabled, projection_buffers)
        self.weights = ModelWeights(projection_buffers=projection_buffers)
        if verify_enabled:
            if not ep4 or self.B not in VERIFY_BATCHES or self.layer_ids != list(range(40)) or keep is not None:
                raise ValueError("Ac4kVerify requires a fresh 40-layer EP4 model at B=4, B=8 or B=16")
            copies = [key for key in VERIFY_UNUSED_COPY_FLAGS if os.environ.get(key) == "1"]
            if copies:
                raise ValueError(f"Ac4kVerify reuses native weights. Disable {', '.join(copies)} or use --ac4k-verify.")
            mixes = {}
        self.timing = {}
        ratios = {R.model_args().compress_ratios[L] for L in self.layer_ids}
        dl = 512 if 1 in ratios else 1024 if 2 in ratios else 1 << 30
        ui = os.environ.get("DSV41_INDEXER", "auto")
        self.use_indexer = (
            (max_ctx > dl) if ui == "auto" else ui == "1"
        )  # indexer top-512 (decode) + sparse prefill: needed beyond 512 compressed entries
        self.dec_idx, self.index_owner = {}, {}
        # Retain only the host inputs that P still needs until it has attached
        # the resident projections. Independent P instances own their own source.
        keep_chunk_model = not (verify_enabled and profile().adaptive_prefill and os.environ.get("DSV41_PONE") == "1")
        retain_prefill_inputs = profile().adaptive_prefill and self.use_indexer
        if retain_prefill_inputs:
            from .upstream.flash.tt import pone_wire

            # Select SP32 vs TP8 before registering host staging for P.
            pone_wire.compose_env(log=log)
        pages_per_user = -(-(max_ctx + 128) // PAGE_TOKENS)
        self.num_pages = num_pages or self.U * pages_per_user
        t0 = time.time()
        if keep is None:
            self.l1_base = self._l1_alloc()
        chain = DSV41DecodeChain(mesh_device, users_per_row=self.U, log=log)  # mesh config, CCL, shared MoE buffers
        self.chain = chain
        self.mc, self.ccl = chain.mesh_config, chain.ccl
        self.pool = PagedKVPool(
            mesh_device,
            self.U,
            self.num_pages,
            len(self.layer_ids),
            max_ctx + 128,
            ring_rows=int(
                os.environ.get("DSV41_RING_ROWS", "128")
            ),  # 160 = window + speculative-decoding slack (tt/spec_paged.py RING_SPEC)
            dtype=kv_dtype,
            scratch_rows=PGM.scratch_rows(self.Up, int(os.environ.get("DSV41_PF_CMAX", "2048")))
            if PGM.MODE != "0"
            else 0,
        )
        self.sink = PagedStateSink(mesh_device, self.pool, self.Up, decode_users=self.U)
        # speculative builds (pool ring rows for the spec runners): the prefill chunk trace also writes the drafter's taps (layers 37-39 stream means of the last 128 positions of every
        # user, tt/prefill_taps.py), which seed the drafter after the prefill instead of replaying the prompt tail through the verify trace. ``tap_n[user]`` = prompt length the stash holds.
        self.tap_n = {}
        if self.pool.ring_rows >= 128 + 127 and taps_possible(self.layer_ids):
            self.sink.taps = PrefillTaps(mesh_device, self.U)
        log(
            f"prefill drafter taps {'ON' if self.sink.taps is not None else 'OFF'} (ring rows {self.pool.ring_rows}, layers {len(self.layer_ids)})"
        )
        self.sources, self.attns, self.built, self.step_groups, pls = {}, {}, [], {}, []
        sh = _Shards()
        # DSV41_ENGRAM_RAM_BG=1 (default off; tail 12-03, pone Engram sharing): the Engram tables' load_ram starts HERE on one background
        # thread, so its ~2 x 95 GB read overlaps the layer build instead of following it (134 s serial [M .45]); joined below where
        # host_rows takes the tables, so everything after that line sees the same tables in RAM as today
        self._engram_bg = (
            start_load_ram_background(sh, [l for l in (1, 14) if l in self.layer_ids])
            if keep is None
            and os.environ.get("DSV41_ENGRAM_RAM_BG", "0") == "1"
            and os.environ.get("DSV41_ENGRAM_RAM", "1") == "1"
            else None
        )
        pool = ThreadPoolExecutor(max_workers=2)
        futs = {}
        submit = lambda L: (
            futs.setdefault(
                L, pool.submit(load_layer, L, True, max_ctx + 128, self.use_indexer, load_experts=keep is None)
            )
            if L in self.layer_ids
            else None
        )
        for L in self.layer_ids[:2]:
            submit(L)
        first_pmoe = None
        for i, L in enumerate(self.layer_ids):
            for L_next in self.layer_ids[
                i + 1 : i + 3
            ]:  # the next two layers of the list (= L + 1, L + 2 for a contiguous list; layer subsets of tests need not be)
                submit(L_next)
            w = futs.pop(L).result()
            if verify_enabled:
                # Only the small base and scale vectors survive the layer load.
                # L0 uses its projection once to derive the embedding coefficients.
                mixes[L] = w["mhc"]["attn"][1:], w["mhc"]["ffn"][1:]
                if L == 0:
                    first_fn = w["mhc"]["attn"][0]
            attn = self._build_attention(L, w, slot=i)
            layer = DSV41Layer(
                mesh_device,
                self.mc,
                self.ccl,
                attn,
                w["norms"],
                w["mhc"],
                w["moe"],
                gate_bias_shift=GATE_CUTOFFS[str(L)],
                users_per_row=self.U,
                moe_buffers=chain.moe_buffers,
                workspace=self.workspace if not keep_chunk_model else None,
                expert_state=None if keep is None else keep["experts"][L],
            )
            if chain.moe_buffers is None:
                chain.moe_buffers = layer.moe.decode.buffers
            if keep_chunk_model:
                pa = DSV41PrefillAttention(attn, w["attn"]["attn_sink"].float(), users=self.Up)
                pa.state_sink = functools.partial(self.sink.write, attn)
                pa.lat_sink = functools.partial(self.sink.write_lat, attn)
                attn.prefill = pa
                pmoe = DSV41PrefillMoE(
                    layer.moe, T=T, buffers=None if first_pmoe is None else first_pmoe.decode.buffers
                )
                first_pmoe = first_pmoe or pmoe
                pls.append((L, DSV41PrefillLayer(layer, pa, pmoe, T=T)))
                if self.uni and (ep4 or L in UNI_LAYERS(self.layer_ids)):
                    from .prefill.unified_moe import DSV41UnifiedMoE

                    if uni_policy.ring_requested():
                        from .upstream.flash.tt import moe_place

                        moe_place.check_prefill_compat(
                            [L], True
                        )  # DSV41_MOE_PLACE: the in-place prefill assumes the sequential layout
                        # ONE weight copy: the unified op reads the decode moe_compute (ring layout) expert weights in place (RING_WEIGHTS mode, needs the
                        # private/updated _ttnncpp); decode and interleaved prefill share the same read-only buffers
                        es = layer.moe.decode.expert_state
                        weights_for_layer = getattr(es, "splitk_weights", None)
                        shared = weights_for_layer(L) if weights_for_layer is not None else (es.tt_w0_w1, es.tt_w2)
                        pls[-1][1].umoe = DSV41UnifiedMoE(
                            mesh_device, L, log=log, ring=shared, gate=layer.moe.gate, ep4=ep4
                        )
                    else:
                        pls[-1][1].umoe = DSV41UnifiedMoE(
                            mesh_device, L, log=log, weights=None if keep is None else keep["umoe"].get(L)
                        )
                    from .upstream.flash.tt import moe_overlap

                    if (
                        moe_overlap.prep_enabled()
                    ):  # DSV41_MO_OVERLAP=1|prep: separate gate / up shared-expert weights for the sub-device matmuls
                        moe_overlap.SDOverlap.get(mesh_device).split_weights(layer.shared)
            key = getattr(attn, "ratio", 0)
            if key not in self.step_groups:
                step = DSV41StepState_paged(attn, max_ctx + 64, self.use_indexer)
                if verify_enabled and key == 1 and 2 in self.step_groups and step.rope is not None:
                    # The two compressed ratios select different positions in
                    # the same YaRN table. Only per-step state differs.
                    step.rope = self.step_groups[2].rope
                self.step_groups[key] = step
            self.weights.register(L, layer, w if retain_prefill_inputs else None)
            self.built.append((L, layer, key))
            self.attns[L] = attn
            del w
            gc.collect()
            if i % 5 == 0 or i == len(self.layer_ids) - 1:
                log(f"built layer {L} ({time.time() - t0:.0f}s)")
        self.log_dram("after layers built")
        if keep_chunk_model and (os.environ.get("DSV41_PF_SPARSE") == "1" or self.use_indexer):
            self.enable_prefill_sparse(c_max=int(os.environ.get("DSV41_PF_CMAX", "2048")))
        self.log_dram("after prefill sparse")
        engram_ids = [l for l in (1, 14) if l in self.layer_ids]
        self.engram_ids = engram_ids
        self.host_rows = (
            HostEngramRows(
                tuple(engram_ids),
                max_batch_size=self.B,
                max_seq_len=max_ctx + 1024,
                tables=(None if self._engram_bg is None else self._engram_bg[0]) if keep is None else keep["tables"],
            )
            if engram_ids
            else None
        )
        if self.host_rows is not None:
            if (
                os.environ.get("DSV41_PF_HASH_FAST", "0") == "1"
            ):  # numpy hash (no 8.4 MB history-row copies per slot); bit-identical ids
                from .upstream.flash.tt.hostopt import TorchFastNgramHash

                self.hasher = TorchFastNgramHash(self.host_rows.engram.hash)
            else:
                self.hasher = RaggedNgramHash(self.host_rows.engram.hash)
            if self._engram_bg is not None:  # (DSV41_ENGRAM_RAM_BG: the background load, joined here)
                t1 = time.time()
                took = self._engram_bg[1].result()
                log(
                    f"Engram tables in process memory (background load {took:.0f}s, waited {time.time() - t1:.0f}s here)"
                )
            if os.environ.get("DSV41_ENGRAM_RAM", "1") == "1" and not all(
                t.in_ram for t in self.host_rows.tables.values()
            ):
                t1 = time.time()
                self.host_rows.load_ram()
                log(f"Engram tables in process memory ({time.time() - t1:.0f}s)")
        # DSV41_DEV_ENGRAM=1 (default off): the decode verify block's Engram rows come from device-resident tables (rows sharded over the chips; tt/engram_dev.py); prefill keeps the host table
        self.dev_engram_tabs = None
        if os.environ.get("DSV41_DEV_ENGRAM") == "1" and self.host_rows is not None and len(engram_ids) == 2:
            self.dev_engram_tabs = None if keep is None else keep.get("dev_tabs")
            if self.dev_engram_tabs is None:
                from .upstream.flash.tt.engram_dev import DevEngramTables

                t1 = time.time()
                self.dev_engram_tabs = DevEngramTables(mesh_device, self.host_rows, engram_ids, log=log)
                log(f"DEV_ENGRAM device tables loaded ({time.time() - t1:.0f}s)")
                self.log_dram("after dev engram tables")
        if keep is None:
            from .galaxy_topology import ac4k_prefill_enabled

            head_cls = DSV41DeviceHead
            if ac4k_prefill_enabled():
                from .prefill.readout import PrefillHead

                head_cls = PrefillHead
            dev_engram = {
                l: DSV41DeviceEngram(mesh_device, l, sh, mesh_config=self.mc, ccl=self.ccl) for l in engram_ids
            }
            embed_weight = sh.get("embed.weight")
            embedding = DSV41DeviceEmbedding(mesh_device, embed_weight, users_per_row=self.U)
            if not verify_enabled:
                del embed_weight
            self.head = head_cls(
                mesh_device, sh.get("norm.weight").float(), sh.get("head.weight"), norm_eps=R.model_args().norm_eps
            )
        else:  # batch independent device weights of the first build
            dev_engram = keep["dev_engram"]
            for e in (
                dev_engram.values()
            ):  # the CCL semaphores were released with the rest of the L1 state (see _release_batch_state)
                e.mesh_config, e.ccl = self.mc, self.ccl
            embedding = keep["embedding"].rebatch(self.U)
            self.head = keep["head"]
        self.dec = DSV41Decoder(mesh_device, self.built, embedding, self.head, dev_engram, step_states=self.step_groups)
        self.dec.mesh_config, self.dec.ccl = self.mc, self.ccl
        if hasattr(
            embedding.weight, "set_ccl"
        ):  # DSV41_EMBED_SHARD=1: the sharded table gathers on the model CCL (tt/device_head.py)
            embedding.weight.set_ccl(self.mc, self.ccl)
        self.dec.samp = self.samp = self._make_sampler(self.U, plain=True)
        # In a P-only service there is no legacy Decoder prefill graph. Its
        # attention/indexer copies would otherwise outlive every request.
        self.prefill_model = None
        if keep_chunk_model:
            self.prefill_model = GenPrefillModel(
                mesh_device, pls, embedding, self.head, dev_engram, self.host_rows, self.Up
            )
            self.prefill_model.set_head_sampling(self.mc, self.ccl)
            self.prefill_model.sink = self.sink
        self.engram_kin = {l: e.kin for l, e in dev_engram.items()}
        self.rows_cat = None
        self.trace_id = None
        self.dtr, self._dpos = {}, None  # decode traces per position bucket, host-tracked positions of the device loop
        self.samp_trace = None  # trace of the sampler (replayed after the step trace by a step with sampled rows)
        self.admitted = False
        self.pool_pages_free = None
        # The release's optional EP32 weight copies use a different expert placement.
        if self.uni and not ep4:
            if os.environ.get("DSV41_UNI_LAYERS", "all").startswith("auto"):
                self._uni_auto(pls)
            if uni_policy.ring_requested() and os.environ.get("DSV41_UNI_COPY_LAYERS", ""):
                self._uni_copy(pls)
        self._keep = {
            "experts": {L: layer.moe.decode.expert_state for L, layer, _ in self.built},
            "umoe": {  # unified-layout expert weights that are a COPY (not the ring-layout decode weights read in place): batch independent, kept too
                L: (pl.umoe.gate_projs, pl.umoe.up_projs, pl.umoe.down_projs)
                for L, pl in pls
                if getattr(pl, "umoe", None) is not None
                and pl.umoe.gate_projs[0] is not self._keep_es(L).get("tt_w0_w1", object())
            },
            "tables": None if self.host_rows is None else self.host_rows.tables,
            "dev_engram": dev_engram,
            "dev_tabs": self.dev_engram_tabs,
            "embedding": embedding,
            "head": self.head,
        }
        if ep4 and keep_chunk_model:
            shared_layers = sum(pl.umoe is not None for _, pl in pls) - len(self._keep["umoe"])
            if shared_layers != len(pls):
                raise ValueError(f"EP4 prefill shares decode expert weights on {shared_layers} of {len(pls)} layers")
            log(f"EP4 prefill uses shared decode expert weights on {shared_layers} layers")
        self.weights.bind_boundaries(embedding.weight, self.head, dev_engram)
        self.state = ModelState.bind(self)
        if verify_enabled:
            from .verify.builder import build_verify
            from .verify.engram.device_rows import DeviceTables

            self.weights.engram_tables = DeviceTables(mesh_device)
            self.verify = build_verify(self, pls, embed_weight, first_fn, mixes)
            del embed_weight, first_fn, mixes
            log(f"Ac4kVerify bound to the 40 resident expert layers, {self.U} slots per TP8 group")
        self.log_dram("model built")
        if keep_chunk_model and os.environ.get("DSV41_MEMLOG") in (
            "1",
            "2",
            "3",
        ):  # trace the DRAM cost of every phase of the traced-chunk prefill
            pm_ = self.prefill_model

            def wrap(name):
                orig = getattr(pm_, name)

                def f(*a, **k):
                    self.log_dram(f"before {name}")
                    if name == "forward_device":
                        self.l1_report("before forward_device")
                    try:
                        r = orig(*a, **k)
                    except Exception:
                        if name == "forward_device":
                            self.l1_report("AT FAILURE")
                        raise
                    self.log_dram(f"after  {name}")
                    return r

                setattr(pm_, name, f)

            for nm in (
                "setup_dyn",
                "teardown_dyn",
                "alloc_inputs",
                "forward_device",
                "begin_chunk",
                "last_logits_traced",
            ):
                if hasattr(pm_, nm):
                    wrap(nm)
            for lid_, pl_ in pm_.layers:  # per-layer DRAM growth inside a (compile or captured) chunk forward
                if lid_ in (0, 2, 3, 10, 20, 21, 30, 39):

                    def fl(*a, _o=pl_.forward, _l=lid_, **k):
                        r = _o(*a, **k)
                        self.log_dram(f"  layer {_l} forward done")
                        return r

                    pl_.forward = fl

                    def wrapm(obj, meth, label, _l=lid_):
                        if not hasattr(obj, meth):
                            return
                        o_ = getattr(obj, meth)

                        def g(*a, **k):
                            self.log_dram(f"  L{_l} before {label}")
                            r = o_(*a, **k)
                            self.log_dram(f"  L{_l} after  {label}")
                            return r

                        setattr(obj, meth, g)

                    if lid_ in (0, 2):  # finer: which stage of the eager compile forward holds the transient peak
                        wrapm(pl_.pa, "forward_dyn", "attention.forward_dyn")
                        wrapm(pl_.pmoe, "forward", "moe.forward")
                        if getattr(pl_.pa, "sparse", None) is not None:
                            wrapm(pl_.pa.sparse, "attend_dyn", "sparse.attend_dyn")
                            if pl_.pa.sparse.indexer is not None:
                                wrapm(pl_.pa.sparse.indexer, "select_dyn", "indexer.select_dyn")
            if getattr(
                ttnn, "_dsv41_memlog_wrapped", False
            ):  # a rebuild (reconfigure): the capture wrappers of the first build stay
                ob, oe = None, None
            else:
                ob, oe = ttnn.begin_trace_capture, ttnn.end_trace_capture
            if ob is not None:
                ttnn._dsv41_memlog_wrapped = True
                ttnn.begin_trace_capture = lambda *a, **k: (
                    self.log_dram("before begin_trace_capture"),
                    setattr(self, "_capturing", True),
                    ob(*a, **k),
                )[2]
                ttnn.end_trace_capture = lambda *a, **k: (
                    oe(*a, **k),
                    setattr(self, "_capturing", False),
                    self.log_dram("after end_trace_capture"),
                )[0]
        log(
            f"model built: {len(self.layer_ids)} layers, U={self.U} users/row (batch {self.B}), pool {self.num_pages} pages/row ({time.time() - t0:.0f}s)"
        )

    def _uni_auto(self, pls):
        """DSV41_UNI_LAYERS=auto: the unified-layout expert weights (~54 MiB/bank/layer) are a SECOND copy next to the moe_compute decode weights, so only
        some layers fit. Add them layer by layer, after everything else (pool, decode weights, Engram, head) is resident, while the free DRAM per bank
        stays above DSV41_UNI_RESERVE_MIB (default 450: the growth from 'model built' to the peak of the traced prefill + decode, 130-390 MiB in the grid
        logs, plus the unified shared buffers). DSV41_UNI_MAX=<n> caps the count."""
        from .prefill.unified_moe import DSV41UnifiedMoE

        mib = 2**20
        per = float(
            os.environ.get("DSV41_UNI_LAYER_MIB", "29.5" if os.environ.get("DSV41_UNI_WDTYPE") == "bfp4" else "54")
        )
        reserve = float(os.environ.get("DSV41_UNI_RESERVE_MIB", "450"))
        cap = int(os.environ.get("DSV41_UNI_MAX", "99"))
        n = 0
        for L, pl in pls:
            mv = ttnn.get_memory_view(self.md, ttnn.BufferType.DRAM)
            free = mv.total_bytes_free_per_bank / mib
            if n >= cap or free - per < reserve:
                break
            kept = (self._keep or {}).get("umoe", {}).get(L)
            pl.umoe = DSV41UnifiedMoE(self.md, L, log=self.log, weights=kept)
            n += 1
        self.uni_layers = [L for L, pl in pls if pl.umoe is not None]
        self.log(
            f"UNI auto: unified prefill MoE on {n}/{len(pls)} layers {self.uni_layers} (reserve {reserve} MiB/bank)"
        )

    def _uni_copy(self, pls):
        """DSV41_UNI_COPY_LAYERS=<auto|list like "2-11,20"> (default OFF; T16): the layers listed (``auto``: ascending, as many as fit) run the unified prefill MoE on their OWN bfp4 weight copy
        (the non-ring unified layout: 88 cores, 29.5 MiB/bank/layer; -29 % expert op at N=1024 vs the ring in place, tests/test_moe_fuse_bench.py MF_WMODE=copy4) instead of reading the decode ring weights in place (the
        other layers keep the in-place read: ONE copy of those). The copies are added after everything else is resident, while the free DRAM per bank stays above DSV41_UNI_COPY_RESERVE_MIB (default 550 =
        the 450 MiB growth reserve of ``_uni_auto`` + 100 MiB margin); DSV41_UNI_COPY_MAX caps the count, DSV41_UNI_COPY_LAYER_MIB (29.5) is the cost per layer. The host cache of a copy layer
        (DSV41_UNIFIED_CACHE/layer_<L>/*BFLOAT4_B*) is built from the checkpoint at the first boot (several minutes per layer).
        """
        from .prefill.unified_moe import DSV41UnifiedMoE

        v = os.environ.get("DSV41_UNI_COPY_LAYERS", "").strip()
        mib = 2**20
        per = float(os.environ.get("DSV41_UNI_COPY_LAYER_MIB", "29.5"))
        reserve = float(os.environ.get("DSV41_UNI_COPY_RESERVE_MIB", "550"))
        cap = int(os.environ.get("DSV41_UNI_COPY_MAX", "99"))
        wanted = None
        if not v.startswith("auto"):
            wanted = set()
            for part in v.split(","):
                lo, _, hi = part.partition("-")
                wanted |= set(range(int(lo), int(hi or lo) + 1))
        done = []
        for L, pl in pls:
            if getattr(pl, "umoe", None) is None or (wanted is not None and L not in wanted):
                continue
            mv = ttnn.get_memory_view(self.md, ttnn.BufferType.DRAM)
            free = mv.total_bytes_free_per_bank / mib
            if len(done) >= cap or free - per < reserve:
                break
            kept = (self._keep or {}).get("umoe", {}).get(L)
            pl.umoe = DSV41UnifiedMoE(self.md, L, log=self.log, weights=kept, wdtype=ttnn.bfloat4_b)
            pl.umoe.hybrid_thr = int(
                os.environ.get("DSV41_UNI_HYBRID", "0")
            )  # fused/unified split of the expert op on copy layers (needs the t16 fused kernel overlay)
            done.append(L)
        self.uni_copy_layers = done
        self.log(
            f"UNI copy: own bfp4 weight copy on {len(done)} layers {done} (reserve {reserve} MiB/bank, {per} MiB/bank/layer); the other unified layers read the decode ring weights in place"
        )

    def _build_attention(self, L, w, slot):
        meta = w["meta"]
        kw = dict(users_per_row=self.U)
        a = (self.md, self.mc, self.ccl, w["attn"], w["freqs_cis"])
        if meta["ratio"] == 0:
            return DSV41PagedAttention(*a, self.pool, slot, **kw)
        idx = self._build_indexer(L, meta, w)
        if meta["is_kv_source"]:
            attn = DSV41PagedCompressedAttention(
                *a, meta["ratio"], w["compressor"], self.pool, slot, L, indexer=idx, **kw
            )
            self.sources[L] = attn
            if (
                meta["ratio"] > 1
            ):  # the decode compressor reads the previous token's [kv|score]; the prefill hand-off fills it per user
                attn.prev_cs = ttnn.zeros(
                    [1, 1, self.U, 1024], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md
                )
            return attn
        return DSV41PagedCompressedAttention(
            *a,
            meta["ratio"],
            None,
            self.pool,
            slot,
            meta["kv_source"],
            source=self.sources[meta["kv_source"]],
            indexer=idx,
            **kw,
        )

    def _build_indexer(self, L, meta, w):
        """Decode indexer of an index-source layer (same construction as DSV41DecodeChain's paged builder); key owners get the key slab, the other index
        sources alias the slab of their kv source."""
        if not (self.use_indexer and "indexer" in w):
            return None
        from .upstream.flash.tt.indexer import colshard_wanted, default_backend

        from .indexer import DSV41DecodeIndexer

        iw = w["indexer"]
        n_alloc = -(-(self.max_ctx // meta["ratio"] + 32) // 32) * 32
        # column-sharded key slab (DSV41_IDX_KEY_SHARD=1, default off: from 65536 entries): 1/cols of the entries per chip, local top-k + candidate all_gather + global top-k
        cs = colshard_wanted(self.max_ctx // meta["ratio"], self.cols)
        idx = DSV41DecodeIndexer(
            self.md,
            iw,
            w["freqs_cis"],
            users_per_row=self.U,
            n_alloc=n_alloc,
            ratio=meta["ratio"],
            key_dtype=ttnn.bfloat8_b,
            fp4_q=True,
            backend="matmul" if cs else default_backend(self.max_ctx // meta["ratio"]),
            colshard=cs,
            mesh_config=self.mc,
            ccl=self.ccl,
        )
        if meta["is_kv_source"]:
            idx.set_key_weights(iw["wk"], iw["k_norm"])
            idx.load_keys(torch.zeros(self.B, 0, 128))
            self.index_owner[L] = idx
            if idx.cs:
                self.log(
                    f"DSV41_IDX_KEY_SHARD layer {L} (ratio {meta['ratio']}): decode index-key slab column-sharded, {idx.n_global} entries -> {idx.n_alloc} per column "
                    f"(+ replicated head slab of {idx.n_head} entries for positions <= {idx.head_pos})"
                )
        else:
            idx.k_cache = self.index_owner[meta["kv_source"]].k_cache
            idx.k_head = self.index_owner[meta["kv_source"]].k_head
            idx._slab_owner = self.index_owner[
                meta["kv_source"]
            ]  # (decode buckets share one prefix view of the slab per step: tt/decode_buckets.py)
        self.dec_idx[L] = idx
        return idx

    def enable_prefill_sparse(self, c_max=2048, max_tokens=None, enable=True):
        """Prefill indexer top-512 + sparse_sdpa for the compressed layers (tt/prefill_sparse.py): exact CSA selection for prompts with > 512 compressed
        entries. Also by env DSV41_PF_SPARSE=1 at model build. ``c_max``: largest prefill chunk. enable=False detaches (dense prefill attention).
        """
        from .prefill.sparse import attach_prefill_sparse

        pas = {L: self.attns[L].prefill for L in self.layer_ids}
        if not enable:
            for pa in pas.values():
                pa.sparse = None
            return {}
        sources = self.weights.prefill_sources()
        if sources:
            idx_w = {i: src["indexer"] for i, src in sources.items() if src["indexer"] is not None}
            sinks = {i: src["sink"] for i, src in sources.items()}
        else:
            sh = _Shards()
            idx_w = {}
            for L in self.layer_ids:
                if L in R.model_args().index_source_layers and L < 40:
                    idx_w[L] = load_layer(L, with_moe=False, max_seq_len=8, with_indexer=True)["indexer"]
            sinks = {L: sh.get(f"layers.{L}.attn.attn_sink").float() for L in self.layer_ids}
        self.prefill_sparse = attach_prefill_sparse(
            pas, idx_w, self.Up, max_tokens or self.max_ctx, c_max, sinks, decode_indexers=self.dec_idx, enable=True
        )
        return self.prefill_sparse

    def enable_apc(self, budget_bytes, policy="pow2"):
        apc = super().enable_apc(budget_bytes, policy)
        if self.prefill_model is None and apc is not None and apc.decode:
            # Release host snapshots enumerate the legacy graph's carried tensors.
            # Prefix hits on the joint path belong to the paged P store.
            self.log("Host decode snapshots require the legacy prefill graph. Using the paged P store.")
            apc.decode = False
        return apc

    def enable_apc_paged(self, free_fn=None, chunk=None):
        """Device-resident block-paged prefix cache (``DSV41_APC_PAGED=1``, tt/apc_paged_model.py): replaces the pool's page allocators by the block index. Needs the single chunk trace, chunk 512 and
        one prefill slot per user; otherwise it stays off (log line) and the host snapshot tier is the only cache. -> the ``PagedApc`` or None.
        """
        from . import apc_paged_model as APM

        if not APM.enabled():
            return None
        chunk = int(chunk or os.environ.get("DSV41_VLLM_CHUNK", "512"))
        try:
            if os.environ.get("DSV41_PONE_APC", "0") == "1":  # pone (tt/p_apc.py): the APC on P's state in rel7's store
                from .upstream.flash.tt.p_apc import PoneApc

                pa, chunk = PoneApc(self, log=self.log), APM.GRID
            else:
                pa = APM.PagedApc(self, chunk, log=self.log)
        except RuntimeError as e:
            self.log(f"APC paged OFF: {e}")
            return None
        pa.free_fn = free_fn
        pa.set_signature(
            (
                tuple(self.layer_ids),
                self.pool.ring_rows,
                str(self.kv_dtype),
                self.Up,
                PGM.MODE,
                chunk,
                pa.zone,
                "paged",
            )
        )
        pa.install()
        self.apc_paged = pa
        self.log(
            f"APC paged ON: {self.rows} rows x {self.U} users, pages/row {pa.idx.caps['pages']}, halo A/B {pa.sizes['halo_a']}/{pa.sizes['halo_b']} slots, {pa.sizes['key']} key blocks, zone {pa.zone}"
        )
        return pa

    def _rows_threads(self, hashes):
        if Model._rpool is None:
            Model._rpool = ThreadPoolExecutor(max(1, len(self.engram_ids)))
        fs = {l: Model._rpool.submit(self.host_rows.rows, l, hashes) for l in self.engram_ids}
        return {l: f.result() for l, f in fs.items()}

    def warm_requests(self, chunk):
        # The inherited request warms only GenPrefillModel's dynamic chunk.
        # Ac4kPrefill warms both SP sizes and DP origins with its own backend.
        if self.prefill_model is None:
            return 0.0, 0
        return super().warm_requests(chunk)

    def warm_serving(self, chunk, s_pad, bucket_users=(), extra_spads=()):
        """Everything a server needs before its first request, in the order that keeps device allocation out of any captured trace: (1) allocate every persistent buffer (prefill
        per-chunk buffers, the full decode loop buffers, every decode bucket), (2) compile every program (prefill chunk, full decode step, every bucket step), (3) capture the traces
        (prefill chunk, full decode, every bucket). A request afterwards only replays traces and copies into persistent tensors. ``bucket_users``: users per mesh row of the
        decode buckets below U. Returns the seconds each phase took."""
        t0 = time.perf_counter()
        B, rows, Up, U, pm = self.B, self.rows, self.Up, self.U, self.prefill_model
        general = Up != U
        zeros = torch.zeros(B, dtype=torch.long)
        filler = self.decode_filler()
        self._admit_idle()
        self.sink.set_lengths(zeros)
        self.sink.set_map([None] * (rows * Up) if general else None)
        self.sink.bind(chunk)
        self.prepare_for_traces(zeros)  # decode loop buffers of the full model + its compile pass
        if pm is not None:
            if getattr(self, "_hooks_set", None) is not pm:
                pm.pre_replay_hooks.append(lambda s0, C_: self.sink.update(s0, C_))
                pm.post_replay_hooks.append(self._post_chunk)
                self._hooks_set = pm
            pm.timing = {}
        extra = sorted({int(x) for x in extra_spads if 0 < int(x) < int(s_pad)}) if Up == U else []
        if PSG.enabled():
            extra = []  # ONE chunk trace serves every prompt length: no small-S_pad context
        # pone (DSV41_PONE=1, tt/pone_wire.py): every prefill runs on P, so rel7's prefill chunk is never compiled or captured (its L1 clashed
        # with P's at 40 layers, G2 r3b; its DRAM is P's); the decode traces below are unchanged
        pone = os.environ.get("DSV41_PONE", "0") == "1"
        if pone:
            extra = []
        first = []
        if extra and os.environ.get("DSV41_PF_EXTRA_FIRST", "0") == "1":
            # ALLOCATION ORDER: the persistent tables of the small context are allocated BEFORE the max-context ones. Allocated afterwards they land in the holes the max-context compile left
            # (its eager temporaries are 16.8 MiB/bank blocks), the eager passes of the captures then find fewer than the 3 such blocks they need (1M, 4 users: OOM). First, they sit at the
            # bottom and every later block stays as contiguous as in a build without the small context.
            cur = pm.dyn
            if not (cur is not None and cur.C == chunk and cur.S_pad == int(s_pad) and pm.dyn_trace is not None):
                first = extra[:1]
        if first:
            self.log_dram(f"before the S_pad {first[0]} prefill context (allocated first)")
            pm.teardown_dyn()
            pm.compile_dyn(chunk, first[0])
            self.warm_key_export(limit=first[0])
            self.log_dram(f"after the S_pad {first[0]} prefill context")
            pm.compile_dyn_extra(chunk, int(s_pad))  # (the small context stays the active one)
            pm.use_dyn(int(s_pad))
            compiled = True
            self.warm_key_export()
        elif pone:
            compiled = False
            self.log(
                "warm_serving: DSV41_PONE=1: rel7's prefill chunk not compiled / captured (every prefill runs on P)"
            )
        else:
            compiled = pm.compile_dyn(chunk, s_pad)
            self.warm_key_export()  # (the max-context export first: with the slice_write export its temporaries need a 32 MiB/bank hole that exists only now; the fill_cache export warms every prefix size)
        # smaller S_pad contexts (DSV41_PF_SMALL_BUCKET): a short prompt replays a chunk trace whose FIFOs / masks / index scores have S_pad / ratio entries instead of max_ctx / ratio.
        # Each owns its carried tables and trace; ALL of them are allocated + compiled here, before the first capture.
        extra_all = extra if compiled else []
        extra = [x for x in extra_all if x not in first]
        for sp_ in extra:
            self.log_dram(f"before the S_pad {sp_} prefill context")
            pm.compile_dyn_extra(chunk, sp_)
            pm.use_dyn(sp_)
            self.warm_key_export(
                limit=sp_
            )  # (a prompt of this context has <= sp_ entries per ratio: only the first prefix sizes ever run)
            pm.use_dyn(int(s_pad))
            self.log_dram(f"after the S_pad {sp_} prefill context")
        self._up1 = None
        S1 = (
            PU1.small_spad(s_pad, chunk) if (compiled and PU1.enabled() and PSG.enabled() and Up == U and U >= 2) else 0
        )
        if S1:
            # DSV41_PF_UP1_SHORT: a second prefill context with ONE slot per mesh row at a small S_pad (own tables, buffers, trace): short from-scratch prompts do not pay for an idle second slot.
            # Allocated + compiled here, before the first capture; the trace is captured with the others below.
            self.log_dram("before the one-slot (Up=1) prefill context")
            self.Up = 1
            try:
                pm.compile_dyn_up(chunk, S1, 1)
                pm.use_dyn(S1)
                self.warm_key_export(limit=S1)
                pm.use_dyn(int(s_pad))
            finally:
                self.Up = Up
                self.sink.set_map(None)
            self._up1 = {"S": S1, "main": int(s_pad), "C": int(chunk)}
            self.log_dram("after the one-slot (Up=1) prefill context")
        # DSV41_PREFILL_SLOT_BUCKETS: chunk traces for k < U slots per mesh row on the carried state of the Up = U context (views of its halos / index-key FIFOs): a lone prompt does not pay for U slots.
        # Allocated + compiled here (own per-chunk tables, input / hand-off buffers), captured with the others below.
        self._slot_ks, self._slot_chunk = [], int(chunk)
        sks = SB.parse(os.environ.get("DSV41_PREFILL_SLOT_BUCKETS"), U) if compiled else []
        if sks and not (PSG.enabled() and Up == U and U >= 2 and PSG.up_batch_enabled() and self._up1 is None):
            self.log(
                f"DSV41_PREFILL_SLOT_BUCKETS={sks} ignored: needs the single chunk trace with DSV41_PREFILL_UP_BATCH=1, Up == U >= 2 and no one-slot (UP1_SHORT) context"
            )
            sks = []
        for k in sks:
            self.log_dram(f"before the {k}-slot prefill context")
            self.Up = k
            try:
                pm.compile_dyn_slots(chunk, int(s_pad), k)
                pm.use_dyn(-k)
                self.sink.set_map([None] * (rows * k))
                self.sink.bind(chunk)
                pm.use_dyn(int(s_pad))
            finally:
                self.Up = Up
            self.log_dram(f"after the {k}-slot prefill context")
        self._slot_ks = sks
        guard = None
        if extra:  # (allocated AFTER the max-context tables: DSV41_PF_EXTRA_FIRST=0)
            # the eager pass right before the max-context capture needs ~17 MiB/bank contiguous (the sharded indexer's scores): keep a hole for it until then (the small contexts' tables and
            # program buffers would otherwise split every such block)
            gm = int(os.environ.get("DSV41_PF_GUARD_MIB", "36"))
            if gm > 0:
                self.mem_report("before the guard hole of the max-context capture")
                guard = self._hold_block(gm)
        t1 = time.perf_counter()
        from .decode_buckets import DecodeBucket

        self.buckets = {}
        feeds = {}
        for Ub in sorted(set(int(u) for u in bucket_users if 0 < int(u) < U)):
            b = DecodeBucket(self, Ub, self.log)
            phys = torch.tensor([(i // Ub) * U + i % Ub for i in range(rows * Ub)], dtype=torch.long)
            tok, pos = filler[phys].clone(), torch.zeros(rows * Ub, dtype=torch.long)
            b.prepare(tok, pos, phys)
            b.compile(tok, pos, phys)
            self.buckets[Ub] = b
            feeds[Ub] = (tok, pos)
            self.log_dram(f"decode bucket U'={Ub} compiled")
        self.buckets_x = {}
        for name in [
            x for x in os.environ.get("DSV41_BUCKET_ABLATE", "").split(",") if x
        ]:  # timing experiments (see DecodeBucket)
            Ub = min(self.buckets) if self.buckets else None
            if Ub is None:
                break
            b = DecodeBucket(self, Ub, self.log, ablate=tuple(name.split("+")))
            phys = torch.tensor([(i // Ub) * U + i % Ub for i in range(rows * Ub)], dtype=torch.long)
            tok, pos = filler[phys].clone(), torch.zeros(rows * Ub, dtype=torch.long)
            b.prepare(tok, pos, phys)
            b.compile(tok, pos, phys)
            self.buckets_x[name] = (b, tok, pos, phys)
        ttnn.synchronize_device(self.md)
        if compiled and self.__dict__.get("apc_paged") is not None:
            self.log_dram("before the paged-APC stores")
            self.apc_paged_build()  # (persistent stores: allocated after every prefill table exists, before the first capture)
            self.log_dram("after the paged-APC stores")
        if compiled and os.environ.get("DSV41_WARM_APC", "1") == "1":
            self.warm_apc()  # (compile-before-capture: the snapshot / restore programs must not first compile while a trace is live)
        pa_ = self.__dict__.get("apc_paged")
        if compiled and pa_ is not None and os.environ.get("DSV41_WARM_XROW", "1") == "1":
            pa_.warm_xrow()  # (cross-row copy: gather / scatter / store slices, no-op unless DSV41_APC_PAGED_XROW=1)
        gc.collect()
        t2 = time.perf_counter()
        if compiled:  # (a (re)capture of the prefill trace: the carried prefill state of every user is gone)
            if guard is not None:
                ttnn.deallocate(guard)
                guard = None
            pm.capture_dyn_trace(chunk)
            self.mem_report(f"after the S_pad {s_pad} chunk trace")
            for sp_ in extra_all:
                pm.use_dyn(sp_)
                pm.capture_dyn_trace(chunk)
                self.mem_report(f"after the S_pad {sp_} chunk trace")
            if self.__dict__.get("_up1") is not None:
                self.Up = 1
                try:
                    pm.use_dyn(self._up1["S"])
                    pm.capture_dyn_trace(chunk)
                    self.mem_report(f"after the one-slot (Up=1) S_pad {self._up1['S']} chunk trace")
                    pm.use_dyn(int(s_pad))
                finally:
                    self.Up = Up
            for k in self.__dict__.get("_slot_ks") or []:
                self.Up = k
                try:
                    pm.use_dyn(-k)
                    pm.capture_dyn_trace(chunk)
                    self.mem_report(f"after the {k}-slot S_pad {s_pad} chunk trace")
                    pm.use_dyn(int(s_pad))
                finally:
                    self.Up = Up
            if extra_all:
                pm.use_dyn(int(s_pad))
            self.__dict__.pop("pf_bucket_of", None)
            if extra and int(os.environ.get("DSV41_PF_GUARD_MIB", "36")) > 0:
                # the eager decode step right before the decode capture needs a ~17 MiB/bank contiguous block (the indexer's score mask): hold one until then
                self.mem_report("before the guard hole of the decode precapture")
                guard = self._hold_block(int(os.environ.get("DSV41_PF_GUARD2_MIB", "36")))
            self.__dict__.setdefault("pf_resume", {}).clear()
            self.__dict__.pop("pf_slot_of", None)
            self.__dict__.pop("pf_slot_owner", None)
        self.release_trace()
        for Ub, b in self.buckets.items():
            b.capture(*feeds[Ub])
        for name, (b, tok, pos, phys) in self.buckets_x.items():
            b.capture(tok, pos)
        if guard is not None:
            ttnn.deallocate(guard)
            guard = None
        if self.trace_id is None:
            # one more eager decode step right before the capture (the program of paged_update_cache of the decode indexer was missing from the program cache at a 1M context with the
            # spec runner built: "Cannot load new binaries during trace capture"); costs one step, state restored
            self._capture_decode(filler, zeros, compile_pass=os.environ.get("DSV41_DEC_PRECAPTURE_WARM", "1") == "1")
        self.log_dram("serving warm-up done (all traces captured)")
        self.mem_report("after the model warm-up (prefill chunk + decode traces captured)")
        t3 = time.perf_counter()
        self.timing["warm_serving"] = {"alloc_compile": t2 - t0, "prefill_compile": t1 - t0, "capture": t3 - t2}
        self.log(
            f"warm_serving: prefill chunk {chunk} / S_pad {s_pad}, decode buckets U' {sorted(self.buckets)} + {U}: compile {t2 - t0:.1f} s, capture {t3 - t2:.1f} s"
        )
        return self.timing["warm_serving"]

    def reconfigure(self, args, max_ctx, num_pages=None, kv_dtype=None, generator_hooks=()):
        if self.ac4k_verify is not None:
            raise RuntimeError("Ac4kVerify capacity and cache layout are fixed at startup. Restart to change them.")
        return super().reconfigure(args, max_ctx, num_pages, kv_dtype, generator_hooks)

    def _release_prefill_traces(self):
        """Release AC4K device state after both traces, before the shared model rebuilds its caches."""
        from .moe_block import set_rs_ccl
        from .prefill.unified_moe import release_shared

        self.close_graphs()
        super()._release_prefill_traces()
        ttnn.synchronize_device(self.md)
        release_shared(self.md)
        set_rs_ccl(None)
        # The next build allocates fresh semaphores and a workspace for the new batch.
        self.md.__dict__.pop("_ac4k_gather_plans", None)
        self.md.__dict__.pop("_ac4k_prefill_mesh_routes", None)
        self.md.__dict__.pop("_dsv41_recursive_halving_plans", None)
        if hasattr(self.md, "_dsv41_moe_verify_workspace"):
            self.md._dsv41_moe_verify_workspace = None


# The upstream adapter and existing AC4K callers import Model by name.
Model = Ac4kModel
