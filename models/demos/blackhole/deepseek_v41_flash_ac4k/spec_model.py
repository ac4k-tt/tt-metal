# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import copy
import os
import time

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import hostopt
from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import CONFIG_PATH, clamp_text
from models.demos.blackhole.deepseek_v41_flash.tt.mtp import BLOCK
from models.demos.blackhole.deepseek_v41_flash.tt.paged_attention import DSV41PagedStepState
from models.demos.blackhole.deepseek_v41_flash.tt.spec_decoder import SpecDecoder
from models.demos.blackhole.deepseek_v41_flash.tt.spec_model import _ucfg, spec_pos_buckets
from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

from .moe_block import load_moe_decode_config
from .spec_paged import SpecIndexer, SpecPagedCompressedAttention, SpecPagedWindowAttention


class _MoEBig(_tt._MoEBig):
    def __init__(self, moe, Tn, buffers):
        from .prefill.layer import DSV41PrefillMoE

        assert Tn % 32 == 0
        self.pm = DSV41PrefillMoE(moe, T=32, buffers=buffers, g=Tn // 32)
        self.decode = self.pm.decode
        self.mesh_device = moe.mesh_device


def _moe_view(moe, Tn, buffers):
    """DSV41MoEBlock over the SAME expert weights / gate with batch_per_device = Tn (own config + scratch buffers)."""
    if Tn > 32 and os.environ.get("DSV41_SPEC_ROWS") == "1":
        mb = _MoEBig(moe, Tn, buffers)
        return mb, mb.decode.buffers
    if getattr(moe, "_verify_layer", None) is not None:
        # Preserve any batch-sized buffers for the next ordinary layer.
        return moe.for_batch(Tn), buffers
    from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers

    md = moe.mesh_device
    text = clamp_text(CONFIG_PATH.read_text(), "spec")
    text = text.replace("batch_per_device: 4 ", f"batch_per_device: {Tn} ", 1)
    text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
        "  shared_expert_ids_to_devices: fully_replicated\n", ""
    )
    cfg = load_moe_decode_config(text, ttnn.Topology.Linear, md)
    if cfg.mesh_shape != tuple(md.shape):
        cfg = cfg.with_mesh_shape(tuple(md.shape))
    if cfg.batch_per_device != Tn:
        cfg = cfg.model_copy(update={"batch_per_device": Tn})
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
    dec = copy.copy(moe.decode)  # shares expert_state, mesh handles, padding flags
    dec.config, dec.buffers = cfg, buffers
    mv = copy.copy(moe)
    mv.decode, mv.decode_config = dec, cfg
    return mv, buffers


class SpecRunner(_tt.SpecRunner):
    def __init__(self, model, k, max_pos=None, drafter=None, draft=True, Ub=None):
        """``drafter``: an existing (root) drafter of a sibling runner (adaptive verification length): shared weights + rings, viewed for this block size."""
        assert (
            (0 if drafter is not None else 1) <= k <= BLOCK
        )  # k = 0: plain-like round (adaptive scheduler's no-spec mode), only as a sibling of a real runner
        self.verify = model.ac4k_verify
        self._replay_ends = None
        if self.verify is not None and (not draft or k not in (3, 5) or Ub not in (None, model.U)):
            raise ValueError("Ac4kVerify uses K=3/5 with the full startup slot capacity")
        self.m, self.k, self.n = model, k, k + 1
        self.draft = draft
        self.md, self.U, self.rows, self.cols, self.B = model.md, model.U, model.rows, model.cols, model.B
        # decode bucket (adapter, Ub < U users per mesh row): the runner steps the users u < Ub of every mesh row (model user r * U + u), over the SAME state (prefix views of prev_cs and of
        # the index-key slab, the model's pool / rings by user index, the first chunks of the drafter); ``phys`` = the model user of every runner row
        self.Ufull, self.phys = model.U, None
        if Ub is not None and Ub < model.U:
            assert drafter is not None, "a bucket runner needs the drafter (first chunks) of the full runner"
            self.U, self.B = int(Ub), self.rows * int(Ub)
            self.phys = torch.tensor([(i // self.U) * model.U + i % self.U for i in range(self.B)], dtype=torch.long)
        n, U = self.n, self.U
        # tail-replay seeding: rows q in [S-128, S) read the window [q-127, q] => the prefill-written ring must hold 255 rows (+k slack) below S
        assert model.pool.ring_rows >= 255 + k or (
            os.environ.get("DSV41_SPEC_FULL_REPLAY") == "1" and model.pool.ring_rows >= 128 + k
        ), (
            f"pool ring_rows {model.pool.ring_rows}: build the model with DSV41_RING_ROWS=288 (160 is enough only with DSV41_SPEC_FULL_REPLAY=1)"
        )
        self.T = U * n
        self.max_pos = max_pos or (model.max_ctx + 64)
        t0 = time.time()
        model.log_dram("spec: before runner build")
        by_id, layers, groups = {}, [], {}
        idx_by_id = {}
        buffers, warmed_moe = None, set()
        # A shared forward trace already owns the layer bindings and position state.
        for L, layer, key in model.built if self.verify is None else ():
            a = model.attns[L]
            v = copy.copy(a)
            v.T, v.U, v.n, v.nq, v.cs_block, v._ucfg = self.T, U, n, n, None, _ucfg(self.T)
            if hasattr(a, "ratio"):
                v.__class__ = SpecPagedCompressedAttention
                v.source = by_id[id(a.source)] if a.source is not None else None
                v.indexer = None
                if self.phys is not None and getattr(a, "prev_cs", None) is not None:
                    from models.demos.blackhole.deepseek_v41_flash.tt.decode_buckets import view_rows

                    v.prev_cs = view_rows(a.prev_cs, U)  # [1,1,Ub,1024] over the SAME buffer
                if a.indexer is not None:
                    assert a.indexer.backend == "matmul", "spec verify needs the matmul indexer backend"
                    iv = copy.copy(a.indexer)
                    iv.__class__ = SpecIndexer
                    iv.n, iv.R = n, U * n
                    if self.phys is not None:
                        iv.T = U
                        iv.U_slab = int(a.indexer.k_cache.shape[0])
                        iv._kc_view = None
                        own = getattr(a.indexer, "_slab_owner", None)
                        iv._slab_owner = idx_by_id[id(own)] if own is not None else None
                        iv._pad_idx = ttnn.from_torch(
                            torch.full((iv.U_slab - U,), -1, dtype=torch.int32),
                            device=self.md,
                            dtype=ttnn.int32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
                        )
                    idx_by_id[id(a.indexer)] = iv
                    v.indexer = iv
            else:
                v.__class__ = SpecPagedWindowAttention
            by_id[id(a)] = v
            lv = copy.copy(layer)
            lv.T, lv.attention = self.T, v
            lv.moe, buffers = _moe_view(layer.moe, self.T, buffers)
            fused = lv.moe.decode.buffers is None
            if fused not in warmed_moe:
                lv.moe.warmup()  # compile pass with the L1 hole (semaphore placement), before any trace exists
                warmed_moe.add(fused)
            if key not in groups:
                src = model.step_groups.get(
                    key
                )  # the decode model's tables of this kind (same rope, same length): shared, not uploaded again
                groups[key] = DSV41PagedStepState(
                    v,
                    max_pos=self.max_pos,
                    with_indexer=model.use_indexer,
                    per_user_valid=model.use_indexer,
                    share_tables=src if src is not None and src.max_pos == self.max_pos else None,
                )
            layers.append((L, lv, key))
        model.log_dram("spec: after layer views + step states")
        if self.verify is not None:
            emb = model.dec.embedding
        else:
            emb = copy.copy(model.dec.embedding)
            emb.pre = ttnn.from_torch(
                torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(self.T, 1, 1, 1),
                device=self.md,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
        if drafter is not None and self.verify is None:
            # Legacy partial-batch runners can receive a prefix view of the draft.
            self.drafter_root = drafter
            self.drafter = drafter.view_n(n)
        else:
            if drafter is not None and drafter is not model.draft.root:
                raise ValueError("Verify and its draft views must belong to the same model")
            self.drafter = model.bind_draft(n, self.max_pos)
            self.drafter_root = model.draft.root
        model.log_dram("spec: after drafter")
        self.siblings, self.round_ms, self.conf = [], None, None
        if self.verify is not None:
            from .verify.sampling import DraftHandoff

            self.dec = DraftHandoff(model, self.drafter, n)
        else:
            self.dec = SpecDecoder(
                self.md, layers, emb, model.head, self.drafter, model.dec.engram, step_states=groups, n=n
            )
        self.dec.enable_sampling(model.mc, model.ccl)
        self.dec.draft_on = draft
        if self.verify is None and getattr(model, "dev_engram_tabs", None) is not None:  # DSV41_DEV_ENGRAM=1
            from .engram_dev import DevEngramRows

            self.dec.dev_rows = DevEngramRows(model.dev_engram_tabs, self.T, n)
        # in-trace sampling of every verify row (DSV41_INTRACE_SAMPLE=1): one sampler over the T = U * n block rows of a mesh row; params uploaded per round (``sample_cfg``), allocated before any trace
        self.dec.samp = self.samp = model._make_sampler(
            self.T, spec=True
        )  # (replayed by trace S of a sampled round only)
        self.sample_cfg = None  # None = greedy rows; else dict(temperature=[B], top_k=[B], top_p=[B], gens=[B generators] | one generator)
        if self.samp is not None and os.environ.get("DSV41_DEMO_SAMPLE"):
            t_, k_, p_ = os.environ["DSV41_DEMO_SAMPLE"].split(":")
            self.sample_cfg = dict(
                temperature=float(t_), top_k=int(k_), top_p=float(p_), gens=torch.Generator().manual_seed(1234)
            )
        self.tid = None
        # position buckets (tt/indexer.py ``set_pos_bucket``): one set of traces per bucket, replayed while every position of the block stays below it
        self.idx_views = list(idx_by_id.values())
        self.pos_buckets = spec_pos_buckets(self.max_pos, k) if self.idx_views else []
        self.tr, self.cur_bucket = {}, None
        # sampled verify (adapter): a round with sampled rows replays three traces, A (verify block -> logits) | S (the in-trace sampler draws every block row) | B (accept / commit / draft over the
        # drawn ids), instead of the single trace; the persistent buffers are allocated here, before any trace
        self.pack_mono = self.pack_b = None
        self.tid_sm = None  # masked trace S (grammar bias before the sampler), only with DSV41_STRUCTURED_SPEC=1
        self.accept_cap = (
            None  # [B] per-row cap of the accept count of the NEXT round (a row whose offer was cut), or None
        )
        self.grammar_packed = (
            None  # int32 [B * n, 4040] (tt/grammar_mask.permute_to_runner layout) for the NEXT round, or None
        )
        self.sampled, self.tid_a, self.tid_s, self.tid_b = self.samp is not None, None, None, None
        self.sample_stats = {"rows": 0}
        # DSV41_SPLIT_TAIL=1 (default off): trace B is captured as B1 (accept / commit / drafter main write -> pack1 = [a | m]) + B2 (the draft -> pack2): the host reads pack1 behind B1 (event wait) while the
        # drafter runs, and the draft tokens are collected by ``finish_tail`` when the plugin asks for them (propose_draft_tokens). Needs the in-trace sampler path, a drafter and HOSTOPT_READBACK.
        self.split_tail = (
            self.sampled
            and bool(self.draft)
            and os.environ.get("DSV41_SPLIT_TAIL", "0") == "1"
            and hostopt.on("READBACK")
            and hasattr(self.dec, "forward_tail1")
        )
        # A static Verify produces its own logits and taps. Its sampler must
        # finish acceptance separately from the one shared Draft replay.
        if self.verify is not None:
            self.split_tail = self.sampled
        self._tail = None
        if self.sampled:
            self.dec.alloc_sampled()
        self.mask_on = self.sampled and getattr(self.dec, "mask_buf", None) is not None
        self.log = model.log
        model.log_dram("spec: after runner build (views + drafter)")
        self.log(f"spec runner built: k={k} n={n} T={self.T} rows/mesh-row ({time.time() - t0:.0f}s)")

    def prepare(self, X, base):
        if self.verify is not None:
            self.m.compile_verify()
        return super().prepare(X, base)

    def capture_trace(self):
        if self.verify is not None:
            self.verify.capture()
        if self.m.draft is not None and self.m.draft.runners.get(self.k) is self:
            return self.m.draft.capture(self)
        return self.capture_tail()

    def capture_tail(self):
        if self.verify is None:
            return super().capture_trace()
        self.dec.capture_acceptance(self)

    def _use(self, base):
        super()._use(base)
        if self.verify is not None:
            # The inherited sampled path expects these two references. Do
            # not put either in tr: release() owns only the per-K traces.
            self.tid_b2 = self.dec.proposals.trace_id
            self.pack_b2 = self.dec.proposals.output

    def release(self):
        super().release()
        self.tid_b2 = self.pack_b2 = None

    def _ensure(self, base):
        if self.verify is None:
            return super()._ensure(base)
        pool = self.m.pool
        growth = []
        offers = self.verify.offered_rows
        for p, pos in enumerate(base.tolist()):
            group, slot = divmod(p, self.U)
            if self.verify.masks[group] & (1 << slot):
                rows = self.n if offers is None else offers[p]
                if not 1 <= rows <= self.n or pos < 0 or pos + rows > self.m.max_ctx:
                    raise ValueError("active Verify rows exceed the runner width or service context")
                if len(pool.allocs[group].pages[p]) * 128 < pos + rows:
                    growth.append((p, pos + rows))
        # Check all active users before mutating any page ownership.
        for p, end in growth:
            pool.grow(p, end)
        if growth:
            pool.sync_page_table()

    def _feed(self, X, base):
        if self.verify is None:
            return super()._feed(X, base)
        # The inherited round has already grown the active slots' KV pages.
        # SampleRows derives sampler controls and ring indices from the
        # same Verify pages. During prepare it consumes the idle output.
        if self.tr:
            self.verify.block(X, base)

    def _taps_seed(self, sel, lens, first, dry=False, draft=True):
        # Only prefill history depends on the prompt length. A dry pass also
        # builds the MTP constants before any graph is captured.
        if self.verify is None or dry or not draft:
            return super()._taps_seed(sel, lens, first, dry=dry, draft=draft)
        if not bool(sel.any()):
            return
        super()._taps_seed(sel, lens, first, draft=False)
        ids, confidence = self.m.draft.seed(sel, lens, first)
        self.d_final[sel] = ids[sel]
        self.conf_final[sel] = confidence[sel]
        self.dev_first[sel] = first[sel]

    def _seed_replay(self, tokens, lens, first):
        # A missing tap replays committed history in fixed-size blocks.
        # Only this call knows each user's true end, independently of force.
        self._replay_ends = lens
        try:
            return super()._seed_replay(tokens, lens, first)
        finally:
            self._replay_ends = None

    def _round(self, X, base, force=None, lazy_tail=False):
        if self.verify is None:
            return super()._round(X, base, force, lazy_tail)
        if self._replay_ends is not None:
            users = [p for p in range(self.B) if self.verify.masks[p // self.U] & (1 << (p % self.U))]
            lengths = (self._replay_ends - base).clamp_max(self.n)
            with self.verify.active_users(users, num_valid_drafts=(lengths[users] - 1).tolist()):
                return self._verify_round(X, base, force, lazy_tail)
        return self._verify_round(X, base, force, lazy_tail)

    def _verify_round(self, X, base, force, lazy_tail):
        offers = self.verify.offered_rows
        if offers is not None and force is not None:
            rows = torch.tensor(offers)
            forced = torch.as_tensor(force).reshape(-1)
            if ((rows > 0) & (forced >= rows)).any():
                raise ValueError("forced acceptance exceeds the slot's offered drafts")
        if self.sample_cfg is None and self.grammar_packed is None:
            answer, accepted, drafts = self._greedy_round(X, base, force, lazy_tail)
        else:
            answer, accepted, drafts = super()._round(X, base, force, lazy_tail)
        self.verify.state.record_acceptance(self.verify.ctrl.data, accepted)
        return answer, accepted, drafts

    def _greedy_round(self, X, base, force, lazy_tail=False):
        """The greedy accept trace and the sampled B1 both publish the same Draft inputs."""
        if self._tail is not None:
            self.finish_tail()
        hostopt.round_hook(self)
        if hostopt.ACTIVE["WARM"]:
            hostopt.warm_start()
        self._ensure(base)
        self._use(base)
        self.dec.set_force(-1 if force is None else force)
        self.dec.set_cap(self.accept_cap)
        self._feed(X, base)
        ttnn.execute_trace(self.md, self.tid, cq_id=0, blocking=False)
        first = self._rb_issue(self.pack_mono)
        if lazy_tail:
            # The greedy packet contains only target IDs and accepted counts.
            # Keep the proposal packet on CQ0 until the scheduler needs its IDs,
            # using the same lifetime and protocol as split sampled decoding.
            ready = ttnn.record_event(self.md, 0)
            proposals = self._rb_issue(self.m.draft.replay())
            self._tail = proposals, ttnn.record_event(self.md, 0)
            ttnn.event_synchronize(ready)
            packet = torch.stack([h.to_torch().reshape(-1) for h in first]).long()
            a = packet[:, : self.T].reshape(self.B, self.n)
            m = packet[:, self.T : self.T + self.U].reshape(self.B)
            return a, m, None
        proposals = self._rb_issue(self.m.draft.replay())
        ttnn.synchronize_device(self.md)
        packets = [torch.cat([a.to_torch().reshape(-1), d.to_torch().reshape(-1)]) for a, d in zip(first, proposals)]
        return self._rb_unpack(torch.stack(packets).long())

    def calibrate(self, X, base, reps):
        if self.verify is None:
            return super().calibrate(X, base, reps)
        # Timed rounds force-accept dummy tokens. The parent restores prev_cs.
        # Restore the corresponding Engram prefix too, including image barriers.
        cache = self.m.host_rows.engram.hash.cache
        user = torch.arange(self.B)[:, None]
        positions = base[:, None] + torch.arange(self.n)
        saved = cache[user, positions]
        try:
            return super().calibrate(X, base, reps)
        finally:
            cache[user, positions] = saved


class AdaptiveSpec(_tt.AdaptiveSpec):
    def all_runners(self):
        return [self.runners[k] for k in self.ks]

    def __init__(self, model, ks, max_pos=None, seed_k=None):
        ks = sorted(set(ks))
        self.plain_ok = (
            0 in ks
        )  # k = 0 candidate: no-spec rounds (verify 1 row/user + write_main, no drafting) with a probe round (with drafting) every DSV41_SPEC_PROBE rounds
        ks = [k for k in ks if k > 0]
        os.environ.setdefault(
            "DSV41_SPEC_CALIB", "3"
        )  # every runner measures its round time when its trace is captured
        self.m, self.ks, self.B = model, ks, model.B
        seed_k = seed_k or (3 if 3 in ks else ks[-1])
        self.runners = {}
        first = SpecRunner(model, seed_k, max_pos=max_pos)
        self.runners[seed_k] = first
        for k in ks:
            if k != seed_k:
                self.runners[k] = SpecRunner(model, k, max_pos=max_pos, drafter=first.drafter_root)
        self.seedr = first
        first.siblings = [self.runners[k] for k in ks if k != seed_k]
        self.probe_every = int(os.environ.get("DSV41_SPEC_PROBE", "16"))
        self.runner0 = self.probe0 = None
        if self.plain_ok:
            self.runner0 = SpecRunner(
                model, 0, max_pos=max_pos, drafter=first.drafter_root, draft=False
            )  # the fast plain round
            self.probe0 = SpecRunner(
                model, 0, max_pos=max_pos, drafter=first.drafter_root, draft=True
            )  # a round with drafting at the same n = 1: refreshes drafts + confidence
            first.siblings += [self.runner0, self.probe0]
        self.k, self.n = max(ks), max(ks) + 1
        self.log = model.log
        self.policy = os.environ.get("DSV41_SPEC_POLICY", "adapt")
        self.times = {}
        self.cal_a, self.cal_b = [float(x) for x in os.environ.get("DSV41_SPEC_CONF_AB", "1,0").split(",")]
        self.hyst = float(os.environ.get("DSV41_SPEC_HYST", "0.0"))
        self.cal_records = []
