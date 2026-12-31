# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Width-specific acceptance and sampling with model-owned Verify and Draft graphs."""

import copy
import os
import time

import torch
from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

import ttnn

from .config import VERIFY_KS
from .draft import BLOCK, L_D, RING
from .moe_block import load_moe_decode_config
from .spec_paged import (
    SpecIndexer,
    SpecPagedCompressedAttention,
    SpecPagedWindowAttention,
)
from .upstream.flash.tt import host1, hostopt
from .upstream.flash.tt import hostloop as HLP
from .upstream.flash.tt import hostloop_tl as HTL
from .upstream.flash.tt.attention import HEAD_DIM, PAD_HEADS
from .upstream.flash.tt.indexer import pos_buckets
from .upstream.flash.tt.moe_block import CONFIG_PATH, clamp_text
from .upstream.flash.tt.paged_attention import DSV41PagedStepState
from .verify.decoder import SpecDecoder
from .verify.feed import BlockFeed
from .verify.round import execute_round


def _ucfg(T):
    return ttnn.create_sharded_memory_config(
        shape=(PAD_HEADS, HEAD_DIM),
        core_grid=ttnn.num_cores_to_corerangeset(min(T, 64), ttnn.CoreCoord(8, 8), row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


class _MoEBig:
    def __init__(self, moe, Tn, buffers):
        from .prefill.layer import DSV41PrefillMoE

        assert Tn % 32 == 0
        self.pm = DSV41PrefillMoE(moe, T=32, buffers=buffers, g=Tn // 32)
        self.decode = self.pm.decode
        self.mesh_device = moe.mesh_device

    def warmup(self):
        self.pm.warmup()

    def forward(self, h, h_tok, forced_routing=None):
        assert forced_routing is None
        return self.pm.forward(h, h_tok)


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


def spec_pos_buckets(max_pos, k):
    """Position-bucket ladder of the spec runner of verification length ``k``: ``DSV41_SPEC_POS_BUCKETS_K<k>`` (comma list, '0' = none) overrides, else ``pos_buckets`` at ``DSV41_SPEC_POS_FACTOR``
    (default 4; DSV41_POS_BUCKETS, when set, still overrides both). A shorter ladder for one runner of an adaptive set saves its captured traces (3-4 per bucket).
    """
    raw = os.environ.get(f"DSV41_SPEC_POS_BUCKETS_K{k}")
    if raw is not None and os.environ.get("DSV41_POS_BUCKETS") is None:
        if raw.strip() in ("", "0"):
            return []
        return sorted({int(x) for x in raw.split(",") if x.strip() and 0 < int(x) < int(max_pos)})
    return pos_buckets(max_pos, int(os.environ.get("DSV41_SPEC_POS_FACTOR", "4")))


class SpecRunner(BlockFeed):
    def __init__(self, model, k, max_pos=None, drafter=None, draft=True, Ub=None):
        """``drafter``: an existing (root) drafter of a sibling runner (adaptive verification length): shared weights + rings, viewed for this block size."""
        assert (
            (0 if drafter is not None else 1) <= k <= BLOCK
        )  # k = 0: plain-like round (adaptive scheduler's no-spec mode), only as a sibling of a real runner
        self.verify = model.ac4k_verify
        if self.verify is not None and (not draft or k not in VERIFY_KS or Ub not in (None, model.U)):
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
                    from .upstream.flash.tt.decode_buckets import view_rows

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
        # Verify commits acceptance separately from the shared Draft replay.
        self._init_sampling_state(model, idx_by_id)
        self.mask_on = self.sampled and getattr(self.dec, "mask_buf", None) is not None
        self.log = model.log
        model.log_dram("spec: after runner build (views + drafter)")
        self.log(f"spec runner built: k={k} n={n} T={self.T} rows/mesh-row ({time.time() - t0:.0f}s)")

    def _init_sampling_state(self, model, idx_by_id):
        """Initialize all trace, grammar, and sampler state shared by the two runner layouts."""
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
        self.pos_buckets = spec_pos_buckets(self.max_pos, self.k) if self.idx_views else []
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
        self.split_tail = self.sampled and (
            self.verify is not None
            or (self.draft and os.environ.get("DSV41_SPLIT_TAIL") == "1" and hostopt.on("READBACK"))
        )
        self._tail = None
        # DSV41_HOST1_SPLIT_A: the bound traces are parted (lists of trace ids, cut before each Engram layer); set by ``_use``
        self._parts, self._parts_ready, self._pend = False, False, None
        self.cut_ids = [L for L, _, _ in self.dec.layers if L in self.dec.engram]
        self.parts_st = dict(n=0, ctrl=0.0, rows=0.0)
        if self.sampled:
            self.dec.alloc_sampled()

    def _ensure(self, base):
        if self.verify is None:
            if self.phys is None:
                self.m.pool.ensure(base + self.n, lookahead=self.n + 16)
            else:
                full = torch.zeros(self.m.B, dtype=torch.long)
                full[self.phys] = base.long()
                self.m.pool.ensure(full + self.n, lookahead=self.n + 16)
            return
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

    def _round_start(self, base, *, sampled):
        if HTL.ON:
            HTL.mark("r0")
        if host1.GC.active and (self.verify is None or sampled):
            host1.GC.round_begin(self.m)
        hostopt.round_hook(self)
        if hostopt.ACTIVE["WARM"]:
            hostopt.warm_start()  # (first call: pins the calling thread, starts the idle-priority spinner; the server's round thread gets it too)
        self._ensure(base)
        self._use(base)
        if HTL.ON:
            HTL.mark("eu")

    def _readback(self, pack=None):
        rows, cols = self.rows, self.cols
        # ``dec.pack`` is re-bound by every traced forward (a capture binds the NEW output tensor): a sampled runner keeps the output buffer of each of its traces
        pk = pack if pack is not None else (self.pack_mono if self.pack_mono is not None else self.dec.pack)
        if os.environ.get("DSV41_READBACK_NB", "1") == "1":
            # issue the row-leader reads without blocking, then wait once: the host readback of a round drops from ~4.2 to ~2.3 ms at 40 layers (tests/test_readback_microbench.py)
            hs = [ttnn.from_device(ttnn.get_device_tensors(pk)[r * cols], blocking=False) for r in range(rows)]
            ttnn.synchronize_device(self.md)
            v = torch.cat([ttnn.to_torch(h).reshape(1, -1) for h in hs]).long()
            if (
                os.environ.get("DSV41_READBACK_CHECK") == "1"
            ):  # debug: every round's pack must equal the blocking per-row read
                ref = torch.cat(
                    [ttnn.to_torch(ttnn.get_device_tensors(pk)[r * cols]).reshape(1, -1) for r in range(rows)]
                ).long()
                assert torch.equal(v, ref), "non-blocking readback differs from the blocking read"
                self._rb_checked = getattr(self, "_rb_checked", 0) + 1
                if self._rb_checked % 50 == 0:
                    print(f"READBACK_CHECK {self._rb_checked} rounds identical", flush=True)
        else:
            v = torch.cat(
                [ttnn.to_torch(ttnn.get_device_tensors(pk)[r * cols]).reshape(1, -1) for r in range(rows)]
            ).long()
        return self._rb_unpack(v)

    def _rb_issue(self, pack=None):
        """DSV41_HOSTOPT_READBACK=1: enqueue the row-leader reads behind the trace (non-blocking): they run on the device queue right after the last op, hidden under the device time."""
        pk = pack if pack is not None else (self.pack_mono if self.pack_mono is not None else self.dec.pack)
        devs = ttnn.get_device_tensors(pk)
        return [ttnn.from_device(devs[r * self.cols], blocking=False) for r in range(self.rows)]

    def _rb_finish(self, hs):
        return self._rb_unpack(
            torch.cat([h.to_torch().reshape(1, -1) for h in hs]).long()
        )  # (tensor method: ~0.05 ms per round cheaper than ttnn.to_torch's wrapper, same values)

    def _rb_unpack(self, v):
        U, n = self.U, self.n
        T_loc = U * n
        a = v[:, :T_loc].reshape(self.B, n)
        mm = v[:, T_loc : T_loc + U].reshape(self.B)
        if not self.draft:  # no-draft round: stale drafts are the caller's business
            self.conf = None
            return a, mm, torch.zeros(self.B, BLOCK, dtype=torch.long)
        return a, mm, self._unpack_proposals(v[:, T_loc + U :])

    def _unpack_proposals(self, packet):
        """Draft IDs and optional confidence fields arrive in block-major order."""
        width = BLOCK * self.U

        def user_rows(fields):
            return fields.reshape(self.rows, BLOCK, self.U).permute(0, 2, 1).reshape(self.B, BLOCK)

        rest = packet[:, width:]
        self.conf = user_rows(rest).float() / 65535.0 if rest.shape[1] == width else None
        return user_rows(packet[:, :width])

    def finish_tail(self):
        """Collect the drafts of the split tail (trace B2) of the last lazy round: -> drafts [B, BLOCK] (and sets ``self.conf``). Waits only for B2's read-backs."""
        hs2, ev2 = self._tail
        self._tail = None
        if HTL.ON:
            HTL.mark("tw")
        ttnn.event_synchronize(ev2)
        if HTL.ON:
            HTL.mark("ev")
        U, rows = self.U, self.rows
        pt = HLP.parse_tail(hs2, rows, U, self.B, BLOCK) if HLP.on("PARSE") else None
        if pt is not None:
            d, self.conf = pt
        else:
            v = torch.cat([h.to_torch().reshape(1, -1) for h in hs2]).long()
            d = self._unpack_proposals(v)
        if HTL.ON:
            HTL.mark("pt")
        return d

    def _round(self, X, base, force=None, lazy_tail=False):
        if self.verify is not None and force is not None and self.verify.offered_rows is not None:
            rows = torch.tensor(self.verify.offered_rows)
            forced = torch.as_tensor(force).reshape(-1)
            if ((rows > 0) & (forced >= rows)).any():
                raise ValueError("forced acceptance exceeds the slot's offered drafts")
        return execute_round(self, X, base, force, lazy_tail)

    def _set_sample_params(self):
        from .service.sampling import set_block_parameters

        set_block_parameters(self, hostopt.on("PACK"))

    def prepare(self, X, base):
        """Eager compile pass (creates every lazily built constant / output) + state snapshot. With several runners ALL of them must be prepared before the FIRST trace is captured:
        a tensor allocated after a trace was captured can land on that trace's (freed) scratch memory and is then overwritten by every replay of that trace (hang).
        """
        if self.verify is not None:
            self.m.compile_verify()
        dec = self.dec
        self.snaps = dec.snapshot_states()
        self._ensure(base)
        for P in (
            self.bucket_list()
        ):  # every bucket's shapes are compiled (and its constants created) before ANY trace exists
            self.set_bucket(P)
            dec.set_force(self.n - 1)
            self._feed(X, base)
            dec.forward()
            ttnn.synchronize_device(self.md)
            dec.restore_states(self.snaps)
        root = self.drafter_root
        if (
            self.phys is None
            and getattr(getattr(self.m, "sink", None), "taps", None) is not None
            and not getattr(root, "_taps_compiled", False)
        ):  # compile pass of the seeding from the prefill taps (nothing selected: no ring row written), before any trace exists
            root._taps_compiled = True
            self._taps_seed(
                torch.zeros(self.B, dtype=torch.bool),
                torch.ones(self.B, dtype=torch.long),
                torch.zeros(self.B, dtype=torch.long),
                dry=True,
            )
        if self.sampled:  # compile pass of the three parts of the sampled round (creates their lazily built tensors before any trace exists)
            for i, P in enumerate(self.bucket_list()):
                self.set_bucket(P)
                dec.set_force(self.n - 1)
                self._feed(X, base)
                dec.forward_verify()
                if i == 0:  # (the sampler does not depend on the context)
                    dec.forward_sampler(False)
                    dec.forward_sampler(True)
                    if self.mask_on:
                        dec.forward_sampler(False, masked=True)
                        dec.forward_sampler(True, masked=True)
                if self.verify is None:
                    dec.forward_tail()
                if self.split_tail:
                    dec.forward_tail1()
                    dec.forward_tail2()
                ttnn.synchronize_device(self.md)
                dec.restore_states(self.snaps)
        if self._parts_ok():
            # DSV41_HOST1_SPLIT_A: the parted variant's programs and its per-layer rows buffers, before any trace exists (the stock pass above made the
            # stock ones: a capture may take either variant)
            dec.split_a = True
            try:
                for P in self.bucket_list():
                    self.set_bucket(P)
                    dec.set_force(self.n - 1)
                    self._feed(X, base)
                    dec.forward()
                    ttnn.synchronize_device(self.md)
                    dec.restore_states(self.snaps)
                    if self.sampled:
                        self._feed(X, base)
                        dec.forward_verify()
                        ttnn.synchronize_device(self.md)
                        dec.restore_states(self.snaps)
            finally:
                dec.split_a = False
            self._parts_ready = True
        if self.verify is None and self.split_tail and (HLP.on("PREFEED") or HLP.switch_file()):
            # (the prefeed's params buffer and a compile of its copy program, before any trace: m = 0 everywhere writes nothing)
            self.pf_alloc()
            # (every copy program a pair of prepared runners can need, compiled now: the copy traces are captured with the B2 traces)
            reg = self.m.__dict__.setdefault("_pf_runners", [])
            if self not in reg:
                reg.append(self)
            for other in reg:
                for src, dst in {(other, self), (self, other), (self, self)}:
                    pk = getattr(src.dec, "pack2", None)
                    if pk is not None:
                        dst.pf_warm(pk, src.U)
            ttnn.synchronize_device(self.md)
        self.set_bucket(None)

    def bucket_list(self):
        """position buckets of this runner, ascending, ending with None (the whole key slab)."""
        return list(self.pos_buckets) + [None]

    def bucket_for(self, mx):
        """the position bucket whose traces serve a block that reaches position ``mx`` (None = the whole key slab)."""
        return next((b for b in self.pos_buckets if mx <= b), None)

    def set_bucket(self, P):
        for iv in self.idx_views:
            iv.set_pos_bucket(P)
        self.cur_bucket = P

    def _use(self, base):
        """bind the traces of the smallest position bucket that covers the block rows (base + n) of every user."""
        P = self.bucket_for(int(base.max()) + self.n + 1)
        t = self.tr[P]
        self.tid_b1, self.tid_b2, self.pack_b1, self.pack_b2 = (
            t.get("tid_b1"),
            t.get("tid_b2"),
            t.get("pack_b1"),
            t.get("pack_b2"),
        )
        self.tid, self.tid_a, self.tid_s, self.tid_sm, self.tid_b, self.pack_mono, self.pack_b = (
            t["tid"],
            t["tid_a"],
            t["tid_s"],
            t.get("tid_sm"),
            t["tid_b"],
            t["pack_mono"],
            t["pack_b"],
        )
        self.cur_bucket = P
        self.cur_logits = t.get("logits")
        self._parts = self.dec.split_a = isinstance(t["tid"], list)

    def capture_trace(self):
        if self.verify is not None:
            self.verify.capture()
        if self.m.draft is not None and self.m.draft.runners.get(self.k) is self:
            return self.m.draft.capture(self)
        return self.capture_tail()

    def capture_tail(self):
        if self.verify is not None:
            return self.dec.capture_acceptance(self)

        dec = self.dec
        from .upstream.flash.tt.device_sampler import SamplerTraces

        self.tr = {}
        parts = self._parts_ok()
        if parts and not self._parts_ready:
            self.log(
                "HOST1 split A: the compile pass ran without DSV41_HOST1_SPLIT_A (no parted programs / rows buffers): stock traces"
            )
            parts = False
        dec.split_a = parts
        for P in self.bucket_list():
            self.set_bucket(P)
            t = {"tid_a": None, "tid_b": None, "tid_s": None, "tid_sm": None, "pack_mono": None, "pack_b": None}
            from .upstream.flash.tt import ovl_pf as _OVL_PF

            # DSV41_OVL_PFHOST builds its hosted-layout programs from a layer's 2nd forward per row count (tt/ovl_pf.py warm): when the
            # compile pass of the server ran a layer once, the hosted programs would first be built inside the capture ("Cannot load new
            # binaries during trace capture"), so the eager warm below runs twice (the second call is hosted)
            # DSV41_SPEC_PRECAPTURE_WARM_N=<n> (default 2 with PFHOST, else 1): eager warm passes per runner before its capture. 2 also cleared the
            # served B=8 "Cannot load new binaries during trace capture" (mhc_mixes_cn) of stack292's c5 candidate
            _n_warm = int(os.environ.get("DSV41_SPEC_PRECAPTURE_WARM_N", "") or (2 if _OVL_PF.enabled() else 1))
            for _warm_i in range(_n_warm):
                if os.environ.get("DSV41_SPEC_PRECAPTURE_WARM", "1") != "1":
                    break
                # one eager step of every traced function right before its capture (programs that were missing from the program cache at a 1M context after the prefill / decode
                # captures: "Cannot load new binaries during trace capture"); state restored after each
                dec.forward()
                ttnn.synchronize_device(self.md)
                dec.restore_states(self.snaps)
                if self.sampled:
                    dec.forward_verify()
                    dec.forward_tail()
                    if self.split_tail:
                        dec.forward_tail1()
                        dec.forward_tail2()
                    ttnn.synchronize_device(self.md)
                    dec.restore_states(self.snaps)
            if parts:
                t["tid"] = self._capture_parts(dec.forward_staged)
            else:
                t["tid"] = ttnn.begin_trace_capture(self.md, cq_id=0)
                dec.forward()
                ttnn.end_trace_capture(self.md, t["tid"], cq_id=0)
            ttnn.synchronize_device(self.md)
            dec.restore_states(self.snaps)
            t["pack_mono"] = dec.pack  # (the output buffer of THIS trace: every capture binds a new one)
            if (
                os.environ.get("DSV41_KEEP_DRAFT_OUT") == "1"
            ):  # (tests: the drafter outputs of this trace, read after a replay)
                t["draft_mono"] = getattr(dec, "draft_out", None)
            if self.sampled:
                if parts:
                    t["tid_a"] = self._capture_parts(dec.verify_staged)
                else:
                    t["tid_a"] = ttnn.begin_trace_capture(self.md, cq_id=0)
                    dec.forward_verify()
                    ttnn.end_trace_capture(self.md, t["tid_a"], cq_id=0)
                t["logits"] = (
                    dec.logits
                )  # (trace A's output buffer of this bucket: read back by the grammar-mask device tests)
                t["tid_s"] = SamplerTraces(self.samp)  # (reads the logits buffer of THIS bucket's verify trace)
                t["tid_s"].capture(dec.forward_sampler)
                if self.mask_on:  # the same sampler behind the grammar bias (replayed by a round that carries a mask)
                    t["tid_sm"] = SamplerTraces(self.samp)
                    t["tid_sm"].capture(lambda fast: dec.forward_sampler(fast, masked=True))
                if self.split_tail:
                    t["tid_b1"] = ttnn.begin_trace_capture(self.md, cq_id=0)
                    dec.forward_tail1()
                    ttnn.end_trace_capture(self.md, t["tid_b1"], cq_id=0)
                    t["pack_b1"] = dec.pack1
                    t["tid_b2"] = ttnn.begin_trace_capture(self.md, cq_id=0)
                    dec.forward_tail2()
                    ttnn.end_trace_capture(self.md, t["tid_b2"], cq_id=0)
                    t["pack_b2"] = dec.pack2
                else:
                    t["tid_b"] = ttnn.begin_trace_capture(self.md, cq_id=0)
                    dec.forward_tail()
                    ttnn.end_trace_capture(self.md, t["tid_b"], cq_id=0)
                    t["pack_b"] = dec.pack
                ttnn.synchronize_device(self.md)
                dec.restore_states(self.snaps)
            self.tr[P] = t
            self.m.log_dram(f"spec: after trace capture (pos bucket {P})")
        if parts:
            self.log(
                f"HOST1 split A: k={self.k} traces A / mono in {len(self.cut_ids) + 1} parts, cut before layers {self.cut_ids}"
            )
        self.set_bucket(None)
        self._use(torch.full((self.B,), self.max_pos))  # (the full-slab traces)
        self.pf_capture()

    def calibrate(self, X, base, reps):
        """Restore both histories even if the timing pass fails."""
        if self.verify is not None:
            cache = self.m.host_rows.engram.hash.cache
            user = torch.arange(self.B)[:, None]
            positions = base[:, None] + torch.arange(self.n)
            saved = cache[user, positions]
        try:
            ws = []
            for _ in range(reps + 1):
                t = time.perf_counter()
                self._round(X, base, torch.full((self.B,), self.n - 1))
                ws.append((time.perf_counter() - t) * 1e3)
            self.round_ms = sorted(ws[1:])[len(ws[1:]) // 2]
        finally:
            if self.verify is not None:
                cache[user, positions] = saved
            self.dec.restore_states(self.snaps)
        self.log(f"spec calibration: k={self.k} n={self.n} T={self.T} round {self.round_ms:.1f} ms")

    def capture(self, X, base):
        """Compile pass + trace capture (state restored). Call AFTER the prefill, before ``seed``; X [B,n] / base [B] any valid block."""
        self.prepare(X, base)
        self.capture_trace()
        reps = int(os.environ.get("DSV41_SPEC_CALIB", "0"))
        if reps > 0:
            self.calibrate(X, base, reps)

    def release(self):
        tids = self.m.__dict__.get("_pf_tids") or {}
        for key in [k for k in tids if k[2] == id(self)]:
            ttnn.release_trace(self.md, tids.pop(key))
        for t in self.tr.values():
            for name in ("tid", "tid_a", "tid_b", "tid_b1", "tid_b2"):
                v = t.get(name)
                if v is not None:
                    for tid in v if isinstance(v, list) else [v]:
                        ttnn.release_trace(self.md, tid)
            if t.get("tid_s") is not None:
                t["tid_s"].release()
            if t.get("tid_sm") is not None:
                t["tid_sm"].release()
        self.tr = {}
        self.tid_b1 = self.tid_b2 = self.pack_b1 = self.pack_b2 = self._tail_pack = None
        self.tid = self.tid_a = self.tid_s = self.tid_sm = self.tid_b = None
        self.pack_mono = self.pack_b = None

    def _capture_all(self, block_of, b0):
        """First use after a release: compile pass + trace capture of this runner and of every sibling (adaptive set) on the block ``block_of(n)`` ([B, n] tokens) at positions ``b0``."""
        B = self.B
        rs = [self] + list(
            self.siblings
        )  # adaptive: every runner of the set captures its trace on the same first block
        blocks = {id(r_): block_of(r_.n) for r_ in rs}
        for r_ in rs:  # phase 1: all compile passes, before ANY trace exists
            r_.prepare(blocks[id(r_)], b0)
        for r_ in rs:  # phase 2: the traces
            r_.capture_trace()
        reps = int(os.environ.get("DSV41_SPEC_CALIB", "0"))
        if os.environ.get("DSV41_SPEC_SWITCHTEST") == "1":  # diagnostic: alternate the traces of the runners
            for it in range(3):
                for r_ in rs:
                    self.log(f"switchtest it {it} -> k={r_.k}")
                    r_._round(blocks[id(r_)], b0, torch.full((B,), r_.n - 1))
            self.log("switchtest done")
        if reps > 0:
            for r_ in rs:
                r_.calibrate(blocks[id(r_)], b0, reps)

    def taps_ready(self, lens, users=None):
        """True when the prefill's drafter taps (tt/prefill_taps.py) hold the last 128 positions of every user of ``users`` (default: every user with a prompt longer than the dummy
        length 1 of an idle row) at the prompt length ``lens``."""
        sink = getattr(self.m, "sink", None)
        if getattr(sink, "taps", None) is None or self.phys is not None:
            return False
        lens = torch.as_tensor(lens).long()
        users = [b for b in range(self.B) if int(lens[b]) > 1] if users is None else list(users)
        return bool(users) and all(self.m.tap_n.get(b) == int(lens[b]) for b in users)

    def seed_from_prefill(self, lens, first, users=None, draft=True):
        """Seed the drafter of ``users`` (default: every user with taps) from the PREFILL's taps: no replay of the prompt tail through the verify trace. ``lens`` [B] prompt lengths (the position
        of the first generated token), ``first`` [B] the first generated token. Writes the drafter's ring rows of the last 128 positions of every selected user (eager, tt/mtp.py
        ``DSparkDrafter.seed_from_taps``), then drafts the first 5 tokens exactly as the last replay round does (token ``first`` at the frontier ``lens - 1``). Rows of the other users are
        untouched; ``dev_first`` / ``d_final`` / ``conf_final`` are updated for the selected users only. Returns (X [B,n] the first block, base [B]).
        """
        B, n = self.B, self.n
        lens = torch.as_tensor(lens).long()
        first = torch.as_tensor(first).long()
        sel = torch.zeros(B, dtype=torch.bool)
        for b in range(B) if users is None else users:
            if self.m.tap_n.get(int(b)) == int(lens[b]) and int(lens[b]) > 0:
                sel[int(b)] = True
        if (
            self.tid is None
        ):  # (after a release) compile pass + trace capture on a block that writes only positions >= the prompt length
            X = torch.zeros(B, self.n, dtype=torch.long)
            X[:, 0] = first
            b0 = torch.clamp(lens, max=self.m.max_ctx - self.n - 1)
            self._capture_all(lambda nn: torch.cat([X[:, :1], torch.zeros(B, nn - 1, dtype=torch.long)], dim=1), b0)
        if getattr(self, "d_final", None) is None:
            self.d_final = torch.zeros(B, BLOCK, dtype=torch.long)
            self.conf_final = torch.zeros(B, BLOCK)
            self.dev_first = torch.zeros(B, dtype=torch.long)
        self._taps_seed(sel, lens, first, draft=draft)
        X0 = torch.zeros(B, n, dtype=torch.long)
        X0[:, 0] = first
        X0[:, 1:] = self.d_final[:, : self.k]
        return X0, lens.clone()

    def _taps_seed(self, sel, lens, first, dry=False, draft=True):
        """Body of ``seed_from_prefill``: per drafter chunk with a selected user, ring rows from the stash + the first drafts. ``dry``: run every chunk with nothing selected (compile pass:
        writes no ring row, keeps no draft). ``draft`` False: only the ring rows (the caller's next verify round drafts).
        """
        from .upstream.flash.tt.prefill_taps import TAP_ROWS

        shared_draft = self.verify is not None and not dry and draft
        if shared_draft and not bool(sel.any()):
            return
        rows, cols = self.rows, self.cols
        taps, Ud = self.m.sink.taps, self.m.U
        root = self.drafter_root
        subs = getattr(root, "subs", [root])
        Uc = taps.Uc
        shard = taps.shard
        up = lambda t, dt, lay=ttnn.ROW_MAJOR_LAYOUT: ttnn.from_torch(
            t.contiguous(),
            device=self.md,
            dtype=dt,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=shard,
        )
        j = torch.arange(TAP_ROWS)
        for c, sub in enumerate(subs):
            assert sub.U == Uc, f"drafter chunk of {sub.U} users != tap chunk {Uc}"
            gb = torch.tensor(
                [[r * Ud + c * Uc + u for u in range(Uc)] for r in range(rows)]
            )  # [rows, Uc] global users of this chunk
            ok = sel[gb]
            if not bool(ok.any()) and not dry:
                continue
            S = lens[gb]  # [rows, Uc]
            # position held by stash slot j of user (r, u): the latest position < S with position % 128 == j (valid: >= 0 and the user is selected)
            p = (S.unsqueeze(-1) - 1) - ((S.unsqueeze(-1) - 1 - j.reshape(1, 1, -1)) % TAP_ROWS)  # [rows, Uc, 128]
            valid = ok.unsqueeze(-1) & (p >= 0)
            pos = torch.where(valid, p, torch.zeros_like(p)).reshape(rows * Uc * TAP_ROWS)
            # selection matrix (ring slot <- stash slot) and keep mask of the ring writes
            perm = torch.zeros(rows, Uc, L_D, TAP_ROWS)
            keep = torch.ones(rows, Uc, L_D, HEAD_DIM)
            ri, ui, ji = valid.nonzero(as_tuple=True)
            slot = p[ri, ui, ji] % RING
            perm[ri, ui, slot, ji] = 1.0
            keep[ri, ui, slot, :] = 0.0
            hidden = taps.chunk_hidden(c)
            sub.seed_from_taps(
                hidden,
                up(pos.to(torch.int32), ttnn.int32),
                up(perm.reshape(rows * Uc, 1, L_D, TAP_ROWS).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                up(keep.reshape(rows * Uc, 1, L_D, HEAD_DIM).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            )
            ttnn.deallocate(hidden)
            if not draft or shared_draft:
                continue
            # first drafts: token ``first`` at the frontier lens - 1 (what the last replay round drafts from)
            t_dev = up(first[gb].reshape(rows * Uc, 1).to(torch.int32), ttnn.uint32)
            f_dev = up((lens[gb] - 1).clamp(min=0).reshape(rows * Uc, 1).to(torch.int32), ttnn.int32)
            d, drafts = sub.draft_full(t_dev, f_dev)
            cq = sub.conf_q
            toks = torch.stack(
                [
                    torch.stack(
                        [
                            ttnn.to_torch(ttnn.get_device_tensors(t)[r * cols]).reshape(-1)[:Uc].long()
                            for r in range(rows)
                        ]
                    )
                    for t in d["tokens"]
                ],
                dim=-1,
            )  # [rows, Uc, 5]
            conf = torch.stack(
                [ttnn.to_torch(ttnn.get_device_tensors(cq)[r * cols]).reshape(BLOCK, Uc).float() for r in range(rows)]
            ).permute(0, 2, 1)  # [rows, Uc, 5]
            for r in range(rows):
                for u in range(Uc):
                    b = int(gb[r, u])
                    if sel[b]:
                        self.d_final[b] = toks[r, u]
                        self.conf_final[b] = conf[r, u] / 65535.0
                        self.dev_first[b] = int(first[b])
        ttnn.synchronize_device(self.md)
        if shared_draft:
            ids, confidence = self.m.draft.seed(sel, lens, first)
            self.d_final[sel] = ids[sel]
            self.conf_final[sel] = confidence[sel]
            self.dev_first[sel] = first[sel]

    def seed(self, tokens, lens, first):
        """tokens [B, L] prompts, lens [B], first [B] (the prefill's first generated token). Seeds the drafter from the prefill's taps when it has them for every user (``seed_from_prefill``), else
        replays [p0_u, S_u) per user (p0 even, >= S-128-1) with forced accepts.
        Returns (X [B,n] the first block (first token + drafts), base [B])."""
        lens = torch.as_tensor(lens).long()
        if self.taps_ready(lens):
            X0, base = self.seed_from_prefill(lens, first)
            if (
                os.environ.get("DSV41_SEED_COMPARE") == "1"
            ):  # oracle: the same state after the replay of the prompt tail, compared in this process; the run continues from the taps' state
                self._compare_with_replay(tokens, lens, first)
                X0, base = self.seed_from_prefill(lens, first)
            return X0, base
        return self._seed_replay(tokens, lens, first)

    def _ring_rows(self, lens):
        """host {user: [3 stages][positions p in [max(0, S - 128), S)] -> ring row [512] fp32} of the drafter's attention rings (diagnostics)."""
        rows, cols, Ud = self.rows, self.cols, self.m.U
        subs = getattr(self.drafter_root, "subs", [self.drafter_root])
        out = {}
        for c, sub in enumerate(subs):
            for s_, a in enumerate(sub.attn):
                devs = ttnn.get_device_tensors(a.cache)
                for r in range(rows):
                    cache = ttnn.to_torch(devs[r * cols]).float().reshape(sub.U, -1, 512)
                    for u in range(sub.U):
                        b = r * Ud + c * sub.U + u
                        S = int(lens[b])
                        ps = list(range(max(0, S - 128), S))
                        out.setdefault(b, [None, None, None])[s_] = cache[u, [p % 160 for p in ps]].clone()
        return out

    def _compare_with_replay(self, tokens, lens, first):
        """DSV41_SEED_COMPARE=1: after the seeding from the taps, run the replay seeding of the same prompts and compare the drafter ring rows of the last 128 positions, the first drafts and
        the confidences (logged)."""
        B = self.B
        r_t = self._ring_rows(lens)
        d_t, c_t = self.d_final.clone(), self.conf_final.clone()
        self._seed_replay(tokens, lens, first)
        r_r = self._ring_rows(lens)
        cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-12))
        allc = [[], [], []]  # per stage: (user, position, cosine)
        for st in range(3):
            for b in range(B):
                S = int(lens[b])
                if S <= 1:
                    continue
                a, b_ = r_t[b][st], r_r[b][st]
                for i in range(a.shape[0]):
                    allc[st].append((b, max(0, S - 128) + i, cos(a[i], b_[i])))
        worst = []
        for st in range(3):
            cc = torch.tensor([c for _, _, c in allc[st]])
            pp = torch.tensor([p for _, p, _ in allc[st]])
            q = cc.quantile(torch.tensor([0.01, 0.05, 0.5]))
            worst.append(
                (
                    float(cc.min()),
                    float(q[0]),
                    float(q[1]),
                    float(q[2]),
                    float((cc < 0.95).float().mean()),
                    int(pp[cc.argmin()]),
                )
            )
        try:
            torch.save(
                {
                    "lens": lens,
                    "ring_taps": r_t,
                    "ring_replay": r_r,
                    "d_taps": d_t,
                    "d_replay": self.d_final,
                    "conf_taps": c_t,
                    "conf_replay": self.conf_final,
                    "cos": allc,
                },
                os.environ.get("DSV41_SEED_COMPARE_DUMP", "/tmp/seed_compare_dump.pt"),
            )
        except Exception as e:  # diagnostics only
            self.log(f"SEED_COMPARE dump failed: {e}")
        same = (d_t[:, : self.k] == self.d_final[:, : self.k]).float().mean(0).tolist()
        self.log(
            "SEED_COMPARE ring rows (replay vs taps) cosine over all (user, position) rows, per stage: "
            + "; ".join(
                f"stage {i}: min {a:.4f} (at position {pm}) p1 {b:.4f} p5 {c:.4f} median {d:.4f}, share < 0.95 {e:.3f}"
                for i, (a, b, c, d, e, pm) in enumerate(worst)
            )
            + f"; first drafts equal per draft index {[round(x, 3) for x in same]}; max |conf diff| {float((c_t - self.conf_final).abs().max()):.4f}; mean conf taps {float(c_t[:, : self.k].mean()):.3f} replay {float(self.conf_final[:, : self.k].mean()):.3f}"
        )

    def _seed_replay(self, tokens, lens, first):
        B, n = self.B, self.n
        # replay length: the last 128 tokens = the full attention window of the drafter (one verify round per 4 replayed tokens, ~115 ms each at B=32, whatever the number of rows to seed)
        tail = 128
        p0 = torch.clamp((lens - tail) // 2 * 2, min=0)
        if (
            os.environ.get("DSV41_SPEC_FULL_REPLAY") == "1"
        ):  # replay the whole prompt (no reliance on the prefill state; ISL <= ~2k) instead of the last 128 tokens
            p0 = torch.zeros_like(p0)
        nbl = -(-(lens - p0) // n)  # blocks per user
        seqs = []
        for b in range(B):
            s = torch.zeros(int(lens[b]) + 1 + n, dtype=torch.long)
            s[: int(lens[b])] = tokens[b, : int(lens[b])].long()
            s[int(lens[b])] = int(first[b])
            seqs.append(s)
        d_final = torch.zeros(B, BLOCK, dtype=torch.long)
        conf_final = torch.zeros(B, BLOCK)
        dev_first = torch.zeros(B, dtype=torch.long)
        for r in range(int(nbl.max())):
            if (
                self.tid is None
            ):  # first use: compile pass + trace capture on the first replay block (writes the same state the replay writes)
                self._capture_all(lambda nn: torch.stack([seqs[b][int(p0[b]) : int(p0[b]) + nn] for b in range(B)]), p0)
            rr = torch.minimum(torch.full((B,), r), nbl - 1)  # finished users repeat their last block (idempotent)
            base = p0 + rr * n
            X = torch.stack([seqs[b][int(base[b]) : int(base[b]) + n] for b in range(B)])
            force = torch.where(rr == nbl - 1, lens - 1 - base, torch.full((B,), n - 1))
            if self.verify is None:
                a, _, d = self._round(X, base, force)
            else:
                # Keep the true prompt ends local to replay. Normal Verify
                # rounds must never inherit a previous request's valid rows.
                users = [p for p in range(B) if self.verify.masks[p // self.U] & (1 << (p % self.U))]
                valid = (lens - base).clamp_max(n)[users] - 1
                with self.verify.active_users(users, num_valid_drafts=valid.tolist()):
                    a, _, d = self._round(X, base, force)
            if r % 8 == 0:
                self.log(f"spec seed: replay block {r}/{int(nbl.max())} (k={self.k})")
            for b in range(B):
                if r == int(nbl[b]) - 1:
                    d_final[b] = d[b]
                    if self.conf is not None:
                        conf_final[b] = self.conf[b]
                    dev_first[b] = a[b, int(lens[b]) - 1 - int(base[b])]
        self.dev_first, self.d_final, self.conf_final = dev_first, d_final, conf_final
        X0 = torch.zeros(B, n, dtype=torch.long)
        X0[:, 0] = torch.as_tensor(first).long()
        X0[:, 1:] = d_final[:, : self.k]
        return X0, lens.clone()

    def run(self, X, base, max_new, eos=None, active=None):
        """X [B,n] (first token + drafts), base [B] = position of the first token. Generates up to ``max_new`` tokens per user (counting the first token).
        -> (gen: list of token lists per user (the first token included), stats dict). ``active``: [B] bool, users that count (padding users are ignored).
        """
        hostopt.begin_run(self)
        B, n, k = self.B, self.n, self.k
        base = base.clone()
        X = X.clone()
        gen = [[int(X[b, 0])] for b in range(B)]
        self.m_hist = [[] for _ in range(B)]  # accepted drafts per round per user
        self.gaps = [
            [] for _ in range(B)
        ]  # gaps[b][i-1] = top1-top2 logit gap of the argmax that produced generated token i (near-tie evidence)
        done = torch.zeros(B, dtype=torch.bool) if active is None else ~torch.as_tensor(active)
        walls, emitted, ms = [], [], []
        top = self.m.max_ctx - n - 1
        while not bool(done.all()):
            t = time.perf_counter()
            a, mm, d = self._round(X, base)
            hostopt.rec(self, k, X, a, mm, d, self.conf)
            walls.append((time.perf_counter() - t) * 1e3)
            if len(walls) <= int(os.environ.get("DSV41_SPEC_DBG", "0")):
                for b_ in range(min(B, 2)):
                    self.log(
                        f"SPEC_DBG round {len(walls)} user {b_} base {int(base[b_])} X {X[b_].tolist()} a {a[b_].tolist()} m {int(mm[b_])} newd {d[b_].tolist()} conf {None if self.conf is None else [round(float(c_), 2) for c_ in self.conf[b_]]}"
                    )
            if self.dec.top2 is None:  # (DSV41_SPEC_TOP2=0: no near-tie evidence)
                gp = torch.full((B, n), float("nan"))
            else:
                v2 = torch.cat(
                    [
                        ttnn.to_torch(ttnn.get_device_tensors(self.dec.top2)[r * self.cols]).reshape(self.U * n, -1)
                        for r in range(self.rows)
                    ]
                ).float()
                t2 = v2.topk(2, dim=-1).values.reshape(B, n, 2)
                gp = t2[..., 0] - t2[..., 1]
            fast_post = hostopt.on("POST") and self.dec.top2 is None
            if fast_post:
                hostopt.post_round(self, a, mm, d, X, k, base, done, gen, emitted, ms, eos, max_new, top)
            for b in () if fast_post else range(B):
                if done[b]:
                    continue
                mb = int(mm[b])
                toks = [int(x) for x in a[b, : mb + 1]]
                if eos is not None and eos in toks:
                    toks = toks[: toks.index(eos) + 1]
                    done[b] = True
                gen[b] += toks
                self.gaps[b] += [float(x) for x in gp[b, : len(toks)]]
                emitted.append(len(toks))
                ms.append(mb)
                self.m_hist[b].append(mb)
                base[b] += mb + 1
                X[b, 0] = a[b, mb]
                X[b, 1 : 1 + k] = d[b, :k]
                if len(gen[b]) >= max_new or int(base[b]) > top:
                    done[b] = True
            # finished users keep running inside the batch: keep their positions fixed (their rows rewrite the same cache slots)
        hostopt.flush(gen, self.m_hist, walls)
        mt = torch.tensor(ms)
        stats = {
            "rounds": len(walls),
            "round_ms": sum(walls) / max(len(walls), 1),
            "tok_per_round": sum(emitted) / max(len(emitted), 1),
            "accepted_per_round": float(mt.float().mean()) if len(ms) else 0.0,
            "p_ge": [float((mt >= j).float().mean()) for j in range(1, k + 1)] if len(ms) else [],
        }
        stats["tok_s_user"] = 1e3 * stats["tok_per_round"] / stats["round_ms"] if walls else float("nan")
        return gen, stats


def parse_ks(spec, default):
    """'1,3,5' -> [1, 3, 5]"""
    return sorted({int(x) for x in str(spec or default).split(",") if x.strip()})


class AdaptiveSpec:
    """Choose an acceptance width. All widths borrow the same model and proposal graph."""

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

    def all_runners(self):
        return [self.runners[k] for k in self.ks]

    def release(self):
        for r in list(self.runners.values()) + [r_ for r_ in (self.runner0, self.probe0) if r_ is not None]:
            r.release()

    def seed(self, tokens, lens, first):
        X0, base = self.seedr.seed(tokens, lens, first)
        for k, r in self.runners.items():
            if k not in self.times and r.round_ms is not None:
                self.times[k] = r.round_ms
        if self.runner0 is not None and self.runner0.round_ms is not None:
            self.times[0] = self.runner0.round_ms
            self.times_probe = self.probe0.round_ms
        for kv in os.environ.get("DSV41_SPEC_TIMES", "").split(","):
            if kv:
                k, v = kv.split(":")
                self.times[int(k)] = float(v)
        self.log(
            f"spec adapt: round-time table (ms) {dict(sorted(self.times.items(), key=lambda kv: str(kv[0])))}"
        )  # (keys: k ints + "probe" once a run has probed: a re-seed after a run sorted int vs str -> TypeError)
        return X0, base

    def _p(self, conf):
        c = conf.clamp(1e-4, 1 - 1e-4)
        if self.cal_a != 1.0 or self.cal_b != 0.0:
            c = torch.sigmoid(self.cal_a * torch.logit(c) + self.cal_b)
        return c

    def expected_tokens(self, conf, active):
        """E[tokens/round] for every candidate k from the confidence probabilities conf [B,5] (mean over the active users)."""
        S = torch.cumprod(self._p(conf[active]), dim=1).mean(0)  # [5] survival P(first j drafts accepted)
        return {k: 1.0 + float(S[:k].sum()) for k in self.ks}

    def choose(self, conf, active):
        self._E = None  # (DSV41_HOSTOPT_POST: the expected-token table of this choice, reused by the round's statistics instead of being computed again)
        if self.policy.startswith("k"):
            return int(self.policy[1:])
        if not bool(active.any()):
            return self.ks[0]
        E = self._E = self.expected_tokens(conf, active)
        score = {k: E[k] / self.times[k] for k in self.ks}
        if self.plain_ok and 0 in self.times:
            score[0] = 1.0 / self.times[0]
        best = max(score, key=score.get)
        cur = getattr(self, "_cur", None)
        if cur is not None and cur in score and score[best] < score[cur] * (1 + self.hyst):
            best = cur
        self._cur = best
        return best

    def run(self, X, base, max_new, eos=None, active=None, policy=None):
        hostopt.begin_run(self)
        B = self.B
        if policy is not None:
            self.policy = policy
        base = base.clone()
        X5 = torch.zeros(B, 1 + BLOCK, dtype=torch.long)
        X5[:, 0] = X[:, 0]
        X5[:, 1:] = self.seedr.d_final
        conf = self.seedr.conf_final.clone()
        gen = [[int(X5[b, 0])] for b in range(B)]
        self.m_hist = [[] for _ in range(B)]
        self.gaps = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool) if active is None else ~torch.as_tensor(active)
        walls, emitted, ms, ks_used, exp_tok = [], [], [], [], []
        cyc = None  # 'cycle:adapt+k1+k3+k5:4' = interleave the policies in windows of 4 rounds on the SAME stream (no re-prefill: A/B within one pass)
        if self.policy.startswith("cycle:"):
            _, names, win = self.policy.split(":")
            cyc = ([x for x in names.split("+")], int(win))
        base_policy = self.policy
        by = {}  # policy -> dict(rounds, wall, emitted, pairs, acc, ks)
        cal = []  # (user, k, conf[5], m): drafts of this round's block vs outcome
        top = self.m.max_ctx - self.n - 1
        last_pol = self.policy
        stale, since_probe, nprobe = (
            False,
            0,
            0,
        )  # stale: the drafts / confidence in X5 / conf belong to an earlier position (after no-draft k = 0 rounds)
        while not bool(done.all()):
            if cyc is not None:
                self.policy = cyc[0][(len(walls) // cyc[1]) % len(cyc[0])]
            probing = False
            probe_due = since_probe >= self.probe_every or self.policy not in ("adapt", "k0") or self.policy != last_pol
            last_pol = self.policy
            if stale and self.policy != "k0" and probe_due:
                k, probing = (
                    0,
                    True,
                )  # refresh drafts + confidence with a drafting k = 0 round, then let the scheduler decide again
            elif stale:
                k = 0
            else:
                k = self.choose(conf, ~done)
            r = (self.probe0 if probing else self.runner0) if k == 0 else self.runners[k]
            n = k + 1
            cur_pol = self.policy
            exp_tok.append(
                1.0
                if (k == 0 or stale)
                else (
                    self._E[k] if (hostopt.on("POST") and self._E is not None) else self.expected_tokens(conf, ~done)[k]
                )
            )
            if len(walls) < 3:
                self.log(
                    f"spec adapt: round {len(walls)} -> k={k} (policy {self.policy}, times { ({q: round(v, 1) for q, v in self.times.items()}) })"
                )
            t = time.perf_counter()
            a, mm, d = r._round(X5[:, :n].contiguous(), base)
            hostopt.rec(r, k, X5[:, :n], a, mm, d, r.conf)
            if len(walls) % 10 == 0:
                self.log(f"spec adapt: round {len(walls)} k={k} done {int(done.sum())}/{B}")
            w = (time.perf_counter() - t) * 1e3
            walls.append(w)
            ks_used.append(k)
            e0 = len(emitted)
            tk = "probe" if probing else k
            if (
                os.environ.get("DSV41_SPEC_FREEZE_TIMES") != "1"
            ):  # test fixture: the table (DSV41_SPEC_TIMES) is not updated by the measured rounds, so the scheduler's k choices depend on the confidences only (comparable streams between runs)
                self.times[tk] = 0.8 * self.times[tk] + 0.2 * w if tk in self.times else w
            if r.dec.top2 is None:  # (DSV41_SPEC_TOP2=0: no near-tie evidence)
                gp = torch.full((B, n), float("nan"))
            else:
                v2 = torch.cat(
                    [
                        ttnn.to_torch(ttnn.get_device_tensors(r.dec.top2)[row * r.cols]).reshape(r.U * n, -1)
                        for row in range(r.rows)
                    ]
                ).float()
                t2 = v2.topk(2, dim=-1).values.reshape(B, n, 2)
                gp = t2[..., 0] - t2[..., 1]
            newconf = r.conf
            fast_post = hostopt.on("POST") and r.dec.top2 is None
            if fast_post:
                hostopt.post_round(
                    self,
                    a,
                    mm,
                    d,
                    X5,
                    BLOCK,
                    base,
                    done,
                    gen,
                    emitted,
                    ms,
                    eos,
                    max_new,
                    top,
                    conf=conf,
                    newconf=newconf,
                    k=k,
                    cal=cal if (k > 0 and not stale) else None,
                    draft=r.draft,
                )
            for b in () if fast_post else range(B):
                if done[b]:
                    continue
                mb = int(mm[b])
                if k > 0 and not stale:
                    cal.append((b, k, [float(x) for x in conf[b]], mb))
                toks = [int(x) for x in a[b, : mb + 1]]
                if eos is not None and eos in toks:
                    toks = toks[: toks.index(eos) + 1]
                    done[b] = True
                gen[b] += toks
                self.gaps[b] += [float(x) for x in gp[b, : len(toks)]]
                emitted.append(len(toks))
                ms.append(mb)
                self.m_hist[b].append(mb)
                base[b] += mb + 1
                X5[b, 0] = a[b, mb]
                if r.draft:
                    X5[b, 1:] = d[b]
                if newconf is not None:
                    conf[b] = newconf[b]
                if len(gen[b]) >= max_new or int(base[b]) > top:
                    done[b] = True
            if k == 0 and not probing:
                stale, since_probe = True, since_probe + 1
            elif r.draft:
                stale, since_probe = False, 0
                nprobe += int(probing)
            st_ = by.setdefault(cur_pol, {"rounds": 0, "wall": 0.0, "emitted": 0, "pairs": 0, "acc": 0, "ks": {}})
            st_["rounds"] += 1
            st_["wall"] += w
            st_["emitted"] += sum(emitted[e0:])
            st_["acc"] += sum(ms[e0:])
            st_["pairs"] += len(emitted) - e0
            st_["ks"][k] = st_["ks"].get(k, 0) + 1
        self.policy = base_policy
        self.cal_records = cal
        hostopt.flush(gen, self.m_hist, walls)
        mt = torch.tensor(ms)
        tot_ms = sum(walls)
        nk = {k: ks_used.count(k) for k in ([0] if self.plain_ok else []) + list(self.ks)}
        nk["probes"] = nprobe
        stats = {
            "rounds": len(walls),
            "round_ms": tot_ms / max(len(walls), 1),
            "tok_per_round": sum(emitted) / max(len(emitted), 1),
            "accepted_per_round": float(mt.float().mean()) if len(ms) else 0.0,
            "p_ge": [float((mt >= j).float().mean()) for j in range(1, BLOCK + 1)] if len(ms) else [],
            "k_hist": nk,
            "policy": self.policy,
            "times": dict(self.times),
            "mean_expected_tokens": sum(exp_tok) / max(len(exp_tok), 1),
        }
        stats["tok_s_user"] = 1e3 * stats["tok_per_round"] / stats["round_ms"] if walls else float("nan")
        stats["by_policy"] = {
            q: {
                "rounds": v["rounds"],
                "round_ms": v["wall"] / max(v["rounds"], 1),
                "tok_per_round": v["emitted"] / max(v["pairs"], 1),
                "accepted_per_round": v["acc"] / max(v["pairs"], 1),
                "k_hist": v["ks"],
            }
            for q, v in by.items()
        }
        for v in stats["by_policy"].values():
            v["tok_s_user"] = 1e3 * v["tok_per_round"] / v["round_ms"]
        return gen, stats

    def conf_report(self):
        """Reliability of the confidence head: per draft position j, conditional (given the prefix accepted) predicted vs observed acceptance in 5 probability bins,
        plus the prefix survival (product) vs observed P(m >= j). Only positions inside the verified block (j <= k of the round) are observed.
        """
        rec = self.cal_records
        out = {"n_records": len(rec), "cond": {}, "surv": {}}
        for j in range(1, BLOCK + 1):
            c_p, c_o, s_p, s_o = [], [], [], []
            for _, k, cf, m in rec:
                if j > k:
                    continue
                s_p.append(float(torch.tensor(cf[:j]).prod()))
                s_o.append(float(m >= j))
                if m >= j - 1:  # position j was actually tested
                    c_p.append(cf[j - 1])
                    c_o.append(float(m >= j))
            for name, P, O in (("cond", c_p, c_o), ("surv", s_p, s_o)):
                if not P:
                    continue
                P, O = torch.tensor(P), torch.tensor(O)
                bins = []
                for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
                    sel = (P >= lo) & (P < hi)
                    if int(sel.sum()):
                        bins.append(
                            (
                                f"{lo:.1f}-{min(hi, 1):.1f}",
                                int(sel.sum()),
                                round(float(P[sel].mean()), 3),
                                round(float(O[sel].mean()), 3),
                            )
                        )
                out[name][j] = {
                    "n": len(P),
                    "pred": round(float(P.mean()), 3),
                    "obs": round(float(O.mean()), 3),
                    "bins": bins,
                }
        return out


def default_ks(U):
    """Candidate verification lengths per users-per-mesh-row (table and rationale in tt/spec_policy.py; the chunked verify rows follow DSV41_SPEC_ROWS)."""
    from .upstream.flash.tt.spec_policy import default_ks as _dk

    return _dk(U, os.environ.get("DSV41_SPEC_ROWS") == "1")


if (
    os.environ.get("DSV41_ROUND_TL") == "1"
):  # round timeline instrumentation (tt/round_timeline.py); not imported, nothing wrapped when unset
    from .upstream.flash.tt import round_timeline

    round_timeline.install()
