# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import moe_overlap, pf_tune
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_model as _tt
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_single as _PS
from models.demos.blackhole.deepseek_v41_flash.tt import trace_dump as _TD  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.h2d import recording, replay
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_layer import PkList, unpack_streams
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_model import (
    DIM,
    HEAD_FUSED,
    REPLAY_BACK,
    T,
    engram_own,
    engram_pk,
    engram_reduce_scatter,
    er_shard,
)
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_taps import TAP_LAYERS
from models.demos.blackhole.deepseek_v41_flash.tt.replay_cfg import replay_tokens, split_enabled


class DSV41PrefillModel(_tt.DSV41PrefillModel):
    def _forward_device(self, bufs, S, s0, C, hook=None, profile=False, dyn=False):
        """One prompt chunk (positions [s0, s0+C) of every user): embedding -> layers (+Engram) -> (last chunk only) head on the chunks holding the
        last real token of each user. Only enqueues device ops (traceable when ``hook`` / ``profile`` are off). Returns {local user: logits shard
        [1,1,1,vocab/cols] of its last token} for the last chunk, else None."""
        tok_dev, erows_dev, _ = bufs
        last = s0 + C >= S
        sink = getattr(self, "sink", None)
        taps = getattr(sink, "taps", None) if dyn else None  # (the traced / dynamic chunk of the hand-off model only)
        part = getattr(
            self, "_part", None
        )  # None | "front" (layers < REPLAY_BACK, ends in the bridge) | "back" (starts from the bridge)
        if (
            dyn and part != "back"
        ):  # traced-chunk mode: the masks are built on the device from the per-chunk tensors, the outputs stay in ``self.dyn_out``
            self.dyn.build_masks()

        def sync(name, t0):
            if profile:
                self.sync(name, t0)

        t0 = time.perf_counter()
        n32 = self.U * C // T // (self.cols if self.cs else 1)
        vc = self._vctx
        xs = (
            None
            if part == "back"
            else [
                self.embedding.forward(
                    ttnn.slice(tok_dev, [c * T, 0], [(c + 1) * T, 1]),
                    *(
                        ()
                        if vc is None
                        else (
                            ttnn.slice(vc["ov"], [0, 0, c * T, 0], [1, 1, (c + 1) * T, DIM]),
                            ttnn.slice(vc["keep"], [0, 0, c * T, 0], [1, 1, (c + 1) * T, 1]),
                        )
                    ),
                )[0]
                for c in range(n32)
            ]
        )
        pres = None if part == "back" else [self.pre32 for _ in xs]
        if part == "back":
            xs, pres = self._bridge_in()
        sync("embedding", t0)
        moe_warm = getattr(self, "_moe_warm", False) or (self.cs and getattr(self, "_moe_warm_colsplit", False))
        if not moe_warm and os.environ.get("DSV41_PREFILL_MOE_WARM", "1") != "0":
            seen = set()
            skipped_ep4 = False
            for _, pl_ in self.layers:
                umoe = getattr(pl_, "umoe", None)
                if umoe is not None and os.environ.get("DSV41_UNI_NODECODE") == "1":
                    continue  # prefill-only unified mode has no legacy weights
                if self.cs and umoe is not None and umoe.ep4:
                    # The column-split EP4 path warms its unified op in the layer loop below.
                    skipped_ep4 = True
                    continue
                if id(pl_.pmoe) not in seen:
                    seen.add(id(pl_.pmoe))
                    pl_.pmoe.warmup()
            self._moe_warm = not skipped_ep4
            self._moe_warm_colsplit = self.cs
        if dyn and _TD.ON:
            _k0 = next(
                (
                    l.pa.sparse.indexer.keys
                    for _, l in self.layers
                    if l.pa.sparse is not None
                    and l.pa.sparse.indexer is not None
                    and l.pa.sparse.indexer.keys is not None
                ),
                None,
            )
            if _k0 is not None:
                _TD.put("keys_start", _k0)
        for lid, pl in self.layers:
            if (part == "front" and lid >= REPLAY_BACK) or (part == "back" and lid < REPLAY_BACK):
                continue
            lm_ = self.__dict__.get("_lmark")
            if lm_ is not None:  # layer-loop profiling (t10): the probe marks the device-op id at the start of every layer
                lm_(lid)
            if dyn and split_enabled():
                self.dyn.back = lid >= REPLAY_BACK  # (the layers of trace B read the first-replay-chunk window tensors)
            if lid in self.engram:
                pk_eng = (
                    engram_pk()
                    and engram_own()
                    and self.cs
                    and getattr(xs, "packed", False)
                    and self.engram[lid].mesh_config is not None
                    and os.environ.get("DSV41_ENGRAM_V2") != "0"
                )
                if not pk_eng:
                    xs, pres = unpack_streams(xs, pres)
                t0 = time.perf_counter()
                fe = (
                    self.engram[lid].forward
                    if os.environ.get("DSV41_ENGRAM_V2") == "0"
                    else self.engram[lid].forward_v2
                )
                er_g = self._er_gather(erows_dev[lid], pl) if er_shard() else None
                erl = er_g if er_g is not None else erows_dev[lid]
                kin = erl.shape[3]
                sl = lambda c: ttnn.to_layout(
                    ttnn.slice(erl, [0, 0, c * T, 0], [1, 1, (c + 1) * T, kin]), ttnn.TILE_LAYOUT
                )  # (to_layout is a no-op for tile rows)
                if (
                    self.cs
                    and engram_own()
                    and fe.__name__ == "forward_v2"
                    and self.engram[lid].mesh_config is not None
                ):
                    # own chunks only: one kv matmul per 8-chunk group + all_to_all of the kv shards (no gather of x, no 8 calls, no reduce_scatter)
                    new = []
                    if pk_eng:  # packed carrier: the chunks are row blocks [32g, 32g+32) of the one packed tensor
                        xp_all = xs[0]
                        n_g = int(xp_all.shape[2]) // T
                        erl_t = None
                        if os.environ.get("DSV41_PF_ENGRAM_RT", "0") == "1" and erl.layout == ttnn.ROW_MAJOR_LAYOUT:
                            erl_t = ttnn.to_layout(
                                erl, ttnn.TILE_LAYOUT
                            )  # ONE row-major -> tile conversion of all the Engram rows instead of one per group (DSV41_PF_ENGRAM_RT=1, default OFF)
                        for g in range(n_g):
                            xg_ = ttnn.slice(xp_all, [0, 0, g * T, 0], [1, 1, (g + 1) * T, int(xp_all.shape[3])])
                            if erl_t is not None:
                                rg = ttnn.slice(
                                    erl_t, [0, 0, g * self.cols * T, 0], [1, 1, (g + 1) * self.cols * T, kin]
                                )
                            else:
                                rg = ttnn.to_layout(
                                    ttnn.slice(erl, [0, 0, g * self.cols * T, 0], [1, 1, (g + 1) * self.cols * T, kin]),
                                    ttnn.TILE_LAYOUT,
                                )
                            new.append(self.engram[lid].forward_v2_own_pk(xg_, rg))
                            ttnn.deallocate(rg)
                            ttnn.deallocate(xg_)
                        if erl_t is not None:
                            ttnn.deallocate(erl_t)
                        new = [ttnn.concat(new, dim=2) if len(new) > 1 else new[0]]
                    else:
                        for g, x in enumerate(xs):
                            rg = ttnn.to_layout(
                                ttnn.slice(erl, [0, 0, g * self.cols * T, 0], [1, 1, (g + 1) * self.cols * T, kin]),
                                ttnn.TILE_LAYOUT,
                            )
                            new.append(self.engram[lid].forward_v2_own(x, rg))
                            ttnn.deallocate(rg)
                elif (
                    self.cs
                ):  # own-token chunks -> replicated 8-chunk groups -> Engram -> back (reduce_scatter of 8 identical copies, x1/8 exact)
                    mc, cc = pl.L.mesh_config, pl.L.ccl
                    new = []
                    for g, x in enumerate(xs):
                        xg = mc.allgather(x, cc, axis=1, dim=0)  # [8T,1,4,D]: chunk 8g + j at rows jT..
                        outs8 = []
                        if (
                            pf_tune._env("DSV41_PFA_ENGRAM_BATCH", "0") == "1" and fe.__name__ == "forward_v2"
                        ):  # ONE T = 8*32 forward per group instead of 8 forwards at T = 32 (same maths, 8x fewer ops / CCLs)
                            rg = ttnn.to_layout(
                                ttnn.slice(erl, [0, 0, g * self.cols * T, 0], [1, 1, (g + 1) * self.cols * T, kin]),
                                ttnn.TILE_LAYOUT,
                            )
                            cat8 = fe(xg, rg)
                        else:
                            for j in range(self.cols):
                                xj = ttnn.slice(xg, [j * T, 0, 0, 0], [(j + 1) * T, 1, xg.shape[2], xg.shape[3]])
                                rj = sl(g * self.cols + j)
                                outs8.append(
                                    fe(xj, rj if fe.__name__ == "forward_v2" else ttnn.reshape(rj, [T, 1, 1, kin]))
                                )
                            cat8 = ttnn.concat(outs8, dim=0)
                        if (
                            os.environ.get("DSV41_PROF_EVERY", "0") != "0"
                        ):  # op-table profiling: drain the device profiler per group
                            ttnn.synchronize_device(self.md)
                            ttnn.ReadDeviceProfiler(self.md)
                        rs8 = engram_reduce_scatter(cat8, cc, outs8)
                        new.append(ttnn.multiply(rs8, 1.0 / self.cols))
                        for t_ in (xg, rs8):
                            ttnn.deallocate(t_)
                        for t_ in (cat8, *outs8):
                            if t_.is_allocated():
                                ttnn.deallocate(t_)
                else:
                    new = [
                        fe(x, sl(c) if fe.__name__ == "forward_v2" else ttnn.reshape(sl(c), [T, 1, 1, kin]))
                        for c, x in enumerate(xs)
                    ]
                for x in xs:
                    ttnn.deallocate(x)
                xs = PkList(new) if pk_eng else new
                if er_g is not None:
                    ttnn.deallocate(er_g)
                sync("engram_dev", t0)
            if taps is not None and lid in TAP_LAYERS:
                # drafter taps (tt/prefill_taps.py): mean over the 4 streams at the input of layers 37 / 38 / 39 (after the Engram), last 128 positions of every user -> persistent stash
                taps.write(TAP_LAYERS.index(lid), xs, pl.L.mesh_config, pl.L.ccl, self.cs, self.sink.bufs[C]["tap"])
            t0 = time.perf_counter()
            outs, pouts = pl.forward(xs, pres, S, s0=s0)
            if xs[0] is not outs[0]:
                for x in xs:
                    ttnn.deallocate(x)
            if pres[0] is not self.pre32:
                for p in pres:
                    ttnn.deallocate(p)
            xs, pres = outs, pouts
            sync("layers", t0)
            if (
                dyn
            ):  # DSV41_PF_LAYER_DUMP=1: the stream-0 output of every layer (+ the key FIFO of the first index owner after every layer)
                _TD.put(f"L{lid}.out", xs[0])
                if _TD.ON:
                    _k = next(
                        (
                            l.pa.sparse.indexer.keys
                            for _, l in self.layers
                            if l.pa.sparse is not None
                            and l.pa.sparse.indexer is not None
                            and l.pa.sparse.indexer.keys is not None
                        ),
                        None,
                    )
                    if _k is not None:
                        _TD.put(f"keys_after_L{lid}", _k)
            if hook is not None:
                xs, pres = unpack_streams(xs, pres)
                hook(lid, xs, pres)
        if dyn and split_enabled():
            self.dyn.back = False
        if part == "front":
            self._bridge_out(xs, pres)
            return None
        xs, pres = unpack_streams(xs, pres)
        if dyn:
            self.dyn_out = (xs, pres)
            return None
        if not last:
            for x in xs:
                ttnn.deallocate(x)
            for p in pres:
                ttnn.deallocate(p)
            return None
        t0 = time.perf_counter()
        lg = self.last_logits(xs, pres, S, s0, C)
        sync("head", t0)
        return lg

    def _compile_dyn_body(self, C, S_pad, after_setup=None):
        assert (
            type(self).last_logits is not DSV41PrefillModel.last_logits
        ), "interleaved prefill needs the ragged hand-off head (GenPrefillModel)"
        t0 = time.perf_counter()
        self.setup_dyn(C, S_pad)
        if after_setup is not None:
            after_setup()  # (the tables of this context exist: allocations that must not split their blocks come now)
        bufs = self.alloc_inputs(C)
        self.active_mask = torch.zeros(self.rows * self.U)
        self.upload_inputs(self.dummy_inputs(C), bufs)
        self.begin_chunk(0, C)
        for part in ("front", "back") if split_enabled() else (None,):
            self._part = part
            self.forward_device(
                bufs, C, 0, C, dyn=True
            )  # compile pass (eager; bounded replay: trace A's ops, then trace B's)
            ttnn.synchronize_device(self.md)
            if part != "front":
                xs0, pres0 = self.dyn_out
                for x in list(xs0) + list(pres0):
                    ttnn.deallocate(x)
        self._part = None
        for _, pl in self.layers:
            pl.pa.reset_dyn()  # before any capture only
        ttnn.synchronize_device(self.md)
        self._dyn_compiled = (C, bufs, t0)

    def run_traced_chunks(self, tokens, chunk, hashes=None, S_pad_max=None):
        """tokens [B, S] -> logits [B, vocab] of the last prompt token. One trace of the chunk forward (C = ``chunk`` tokens per user, multiple of
        128), replayed for every chunk; the last partial chunk is padded. The first call compiles + captures (``self.timing['compile']``).
        """
        B, S = tokens.shape
        C = chunk
        assert C % 128 == 0 and B == self.rows * self.U
        n = -(-S // C)
        S_pad = n * C
        self.timing = {}
        self.S, self.plan = S, [(c * C, C) for c in range(n)]
        if self.engram and hashes is None:
            hashes = self.host_rows.hashes(tokens, 0)
        want = S_pad_max or S_pad
        if getattr(self, "dyn", None) is None or self.dyn.C != C or self.dyn.S_pad != want:
            self.teardown_dyn()
            self.setup_dyn(C, want)
        pad = lambda t: torch.cat([t, t[:, -1:].expand(B, S_pad - S, *t.shape[2:])], dim=1) if S_pad > S else t
        tk, hs = pad(tokens), None if hashes is None else pad(hashes)
        bufs = self.alloc_inputs(C)
        rep = split_enabled()
        p0 = None
        if rep:
            assert not moe_overlap.enabled(), "DSV41_PF_REPLAY: no segmented (moe_overlap) trace"
            lens_ = getattr(getattr(self, "sink", None), "lens", None)
            lens_ = torch.full((B,), S) if lens_ is None else lens_
            self.dyn.p0 = self.replay_zone_starts(lens_, C)
            p0 = min(self.dyn.p0)
            print(
                f"REPLAY: R={replay_tokens()} C={C} p0 per row={self.dyn.p0} -> layers {REPLAY_BACK}-39 run in {n - p0 // C} of {n} chunks",
                flush=True,
            )
        else:
            self.dyn.p0 = None

        def prep(ci):
            return self.prep_inputs(tk[:, ci * C : (ci + 1) * C], None if hs is None else hs[:, ci * C : (ci + 1) * C])

        def prep_rec(ci):
            """prep + ALL the host work of the chunk's uploads (Engram rows tensors, rope tables, masks, sink index tables) in the worker thread; the
            device copies are only recorded and replayed by the main thread."""
            t0 = time.perf_counter()
            pre = prep(ci)
            t1 = time.perf_counter()
            with recording() as ops:
                self.upload_inputs(pre, bufs)
                t2 = time.perf_counter()
                self.begin_chunk(ci * C, C)
            t3 = time.perf_counter()
            tm = self.timing
            tm["w_prep"] = tm.get("w_prep", 0.0) + t1 - t0
            tm["w_upload"] = tm.get("w_upload", 0.0) + t2 - t1
            tm["w_begin"] = tm.get("w_begin", 0.0) + t3 - t2
            return ops

        pool = ThreadPoolExecutor(1)
        if self.dyn_trace is None:  # compile pass (eager, chunk 0), then capture
            t0 = time.perf_counter()
            self.upload_inputs(prep(0), bufs)
            self.begin_chunk(0, C)
            if rep:  # compile pass: trace A's ops, then trace B's (the bridge is allocated here)
                self._part = "front"
                self.forward_device(bufs, S, 0, C, dyn=True)
                self._part = "back"
                self.forward_device(bufs, S, 0, C, dyn=True)
                self._part = None
            else:
                self.forward_device(bufs, S, 0, C, dyn=True)
            ttnn.synchronize_device(self.md)
            own_head = (
                type(self).last_logits is DSV41PrefillModel.last_logits
            )  # subclasses with their own head (ragged hand-off) keep it
            xs0, pres0 = self.dyn_out
            if own_head and HEAD_FUSED:
                self._head_fused_alloc(xs0[0], pres0[0])
            elif own_head:
                # head trace FIRST: its persistent buffers must exist before the chunk trace is captured (nothing may be allocated between replays)
                self.head_in, self.head_pre = ttnn.clone(xs0[0]), ttnn.clone(pres0[0])
                # one stash per user: the head trace's temporaries may overlap the chunk trace's outputs, so every needed chunk of the stream
                # is copied out before the first head replay
                self.head_stash = [(ttnn.clone(xs0[0]), ttnn.clone(pres0[0])) for _ in range(self.U)]
            for x in list(xs0) + list(pres0):
                ttnn.deallocate(x)
            if own_head and HEAD_FUSED:
                self._head_fused_capture()
            elif own_head:
                self.head_traces = {}
                for key in range(self.cols) if self.cs else [None]:
                    self._head_body(key)  # compile
                    ttnn.synchronize_device(self.md)
                    tid = ttnn.begin_trace_capture(self.md, cq_id=0)
                    out_t = self._head_body(key)
                    ttnn.end_trace_capture(self.md, tid, cq_id=0)
                    self.head_traces[key] = (tid, out_t)
            for _, pl in self.layers:
                pl.pa.reset_dyn()  # before any capture only
            ttnn.synchronize_device(self.md)
            self._warm_gather_plans(C)
            if (
                moe_overlap.enabled()
            ):  # the shared expert / dispatch overlap switches sub-device managers: segmented trace
                ov = moe_overlap.SDOverlap.get(self.md)
                self.dyn_trace = moe_overlap.SegTrace(self.md)
                ov.seg = self.dyn_trace
                self.dyn_trace.begin()
                self.forward_device(bufs, S, 0, C, dyn=True)
                self.dyn_trace.end()
                ov.seg = None
            elif rep:

                def warm(
                    part,
                ):  # one more eager pass of the half right before ITS capture (same allocation state: no program may be compiled inside a capture)
                    self._part = part
                    self.forward_device(bufs, S, 0, C, dyn=True)
                    ttnn.synchronize_device(self.md)
                    if part == "back":
                        for x in list(self.dyn_out[0]) + list(self.dyn_out[1]):
                            ttnn.deallocate(x)
                    self._part = None

                warm("front")
                tr0 = self._trace_region_mib()
                _PS.CAPTURING[0] = True
                self._part = "front"
                self.dyn_trace = ttnn.begin_trace_capture(self.md, cq_id=0)
                self.forward_device(bufs, S, 0, C, dyn=True)
                ttnn.end_trace_capture(self.md, self.dyn_trace, cq_id=0)
                ttnn.synchronize_device(self.md)
                self._log_chunk_trace(C, tr0)
                _PS.CAPTURING[0] = False
                self._part = None
                warm("back")
                for _, pl in self.layers:
                    pl.pa.reset_dyn()
                ttnn.synchronize_device(self.md)
                _PS.CAPTURING[0] = True
                tr0 = self._trace_region_mib()
                self._part = "back"
                self.dyn_trace_b = ttnn.begin_trace_capture(self.md, cq_id=0)
                self.forward_device(bufs, S, 0, C, dyn=True)
                ttnn.end_trace_capture(self.md, self.dyn_trace_b, cq_id=0)
                self._part = None
                _PS.CAPTURING[0] = False
                ttnn.synchronize_device(self.md)
                self._log_chunk_trace(C, tr0)
            else:
                tr0 = self._trace_region_mib()
                self.dyn_trace = ttnn.begin_trace_capture(self.md, cq_id=0)
                _PS.CAPTURING[0] = True
                self.forward_device(bufs, S, 0, C, dyn=True)
                _PS.CAPTURING[0] = False
                ttnn.end_trace_capture(self.md, self.dyn_trace, cq_id=0)
                ttnn.synchronize_device(self.md)
                self._log_chunk_trace(C, tr0)
            ttnn.synchronize_device(self.md)
            self.timing["compile_and_capture"] = time.perf_counter() - t0
        MODE = os.environ.get(
            "DSV41_PF_ASYNC", "1"
        )  # "1" async, "0" sync (host work still prepared in the worker), "legacy": the original loop
        legacy = MODE == "legacy"
        fut = pool.submit(prep if legacy else prep_rec, 0)
        t_run = time.perf_counter()
        # Asynchronous replay loop (DSV41_PF_ASYNC=1): the per-chunk uploads and the trace are enqueued on CQ 0 (in-order: a chunk's uploads only land
        # after the previous replay finished), so the host work of chunk i+1 (index tables, Engram rows, uploads) overlaps the replay of chunk i. The
        # host runs at most 1 replay ahead (event of replay ci-1 awaited before chunk ci's copies). Chunks whose post hooks read the replay's outputs
        # (ragged last-token head) synchronize as before. DSV41_PF_ASYNC=0 restores the per-chunk synchronize_device.
        events = []
        PF_ASYNC = MODE == "1"  # traced chunk replays enqueued without a per-chunk device sync
        for ci in range(n):
            t0 = time.perf_counter()
            if PF_ASYNC and ci >= 1:
                # host copies block (holding the GIL) until the queue reaches them, i.e. until the previous replay is done: wait for it in a
                # GIL-free call so the worker thread keeps preparing chunk ci+1, then the copies are only a few ms
                ttnn.event_synchronize(events[ci - 1])
            t_ev = time.perf_counter()
            ops = fut.result()
            if ci + 1 < n:
                fut = pool.submit(prep if legacy else prep_rec, ci + 1)
            t_g = time.perf_counter()
            if legacy:
                self.upload_inputs(ops, bufs)
                t_u = time.perf_counter()
                self.begin_chunk(ci * C, C)
                t1 = time.perf_counter()
            else:
                replay(ops)
                del ops
                t_u = time.perf_counter()
                t1 = t_u
            if isinstance(self.dyn_trace, moe_overlap.SegTrace):
                self.dyn_trace.replay()
            else:
                ttnn.execute_trace(self.md, self.dyn_trace, cq_id=0, blocking=False)
                if rep and ci * C >= p0:  # replay zone: layers REPLAY_BACK.. (trace B) on this chunk too
                    ttnn.execute_trace(self.md, self.dyn_trace_b, cq_id=0, blocking=False)
            need = (not PF_ASYNC) or any(
                getattr(hk, "needs_sync", lambda s0_, C_: True)(ci * C, C) for hk in self.post_replay_hooks
            )
            if PF_ASYNC:
                events.append(ttnn.record_event(self.md, 0))
            if need:
                ttnn.synchronize_device(self.md)
                for (
                    hk
                ) in (
                    self.post_replay_hooks
                ):  # e.g. the ragged last-token head: dyn_out = (xs, pres) is valid for THIS chunk only
                    hk(ci * C, C)
            t2 = time.perf_counter()
            if os.environ.get(
                "DSV41_PROF_REPLAY"
            ):  # device-profiler drain after every replay (profiling runs only; excluded from the timing)
                ttnn.ReadDeviceProfiler(self.md)
            tm = self.timing
            tm["dev_wait"] = tm.get("dev_wait", 0.0) + t_ev - t0
            tm["gather_wait"] = tm.get("gather_wait", 0.0) + t_g - t_ev
            tm["upload"] = tm.get("upload", 0.0) + t_u - t_g
            tm["begin_chunk"] = tm.get("begin_chunk", 0.0) + t1 - t_u
            tm["host_per_chunk"] = tm.get("host_per_chunk", 0.0) + t1 - t_ev
            tm["replay_per_chunk"] = tm.get("replay_per_chunk", 0.0) + t2 - t1 + t_ev - t0
            if n > 4 and (ci + 1) % 8 == 0:
                print(f"  traced chunk {ci + 1}/{n} enqueued at {time.perf_counter() - t_run:.1f} s", flush=True)
        t0 = time.perf_counter()
        ttnn.synchronize_device(self.md)
        self.timing["replay_per_chunk"] += time.perf_counter() - t0
        pool.shutdown()
        t0 = time.perf_counter()
        if type(self).last_logits is DSV41PrefillModel.last_logits:
            out = (self.last_logits_fused if HEAD_FUSED else self.last_logits_traced)(S, (n - 1) * C, C)
        else:
            xs, pres = self.dyn_out
            lg = self.last_logits(xs, pres, S, (n - 1) * C, C)
            out = self.read_logits(lg)
        self.timing["head_readback"] = time.perf_counter() - t0
        self.timing["total_replay_loop"] = time.perf_counter() - t_run
        return out
