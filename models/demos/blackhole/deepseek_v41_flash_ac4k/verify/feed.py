# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-side token, position and Engram uploads for ordinary and pre-fed blocks."""

import os
import time

import torch

import ttnn

from ..upstream.flash.tt import engram_native, host1, hostopt
from ..upstream.flash.tt import hostloop as HLP
from ..upstream.flash.tt import hostloop_tl as HTL


class BlockFeed:
    """The shared forward graph consumes one control page. Ordinary buckets pack layer rows separately."""

    def _feed(self, X, base):
        """X [B, n] block tokens, base [B] position of column 0."""
        if self.verify is not None:
            # Prepare consumes the idle output until all traces are captured.
            if self.tr:
                self.verify.block(X, base)
            return
        if self.dec.split_a:
            self._feed_ctrl(X, base)
            for lid in self.cut_ids:
                self._feed_layer(lid)
            return
        m, B, n = self.m, self.B, self.n
        rows_d = {}
        if getattr(self.dec, "dev_rows", None) is not None:
            # DSV41_DEV_ENGRAM=1: the host only writes the token history cache + the committed lookbacks into the widened ctrl; hash / gather / dequant / combine run in the verify trace
            from ..upstream.flash.tt.engram_dev import fill_ctrl

            dv = self.dec.dev_rows
            if getattr(self, "_dev_st", None) is None:
                self._dev_st = dict(cache=m.host_rows.engram.hash.cache.numpy(), tmap=dv.tabs.tmap, dead=dv.tabs.dead)
            if dv.check:
                self._dev_check(dv, X, base)
            pos = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1)
            prepared = self.dec.prepare_packed_dev(
                X.reshape(-1),
                pos,
                lambda c: fill_ctrl(c, X, base, self._dev_st, rows=self.phys, w=dv.W),
                dv.CW,
            )
            self.dec.upload_packed_inputs(prepared)
            return
        pf = hostopt.PF.take(self, X, base) if hostopt.on("PREFETCH") else None
        if pf is not None:
            # DSV41_HOSTOPT_PREFETCH=1 hit: the hash look-ups / table gather / dequant of this exact block were computed by the helper thread during the engine's scheduling; here only the cache writes,
            # the ctrl columns and the upload remain (same bits as the branch below)
            comp, cat = pf
            self._fast_hash().commit(comp, base, rows=self.phys)
            fr = self._fast_rows()
            pos = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1)
            self.dec.upload_packed_inputs(self.dec.prepare_packed_cat(X.reshape(-1), cat, fr.order, pos))
            return
        if (
            m.host_rows is not None
            and hostopt.on("ENGRAM")
            and not getattr(self, "_fast_off", False)
            and self._fast_rows().usable()
        ):
            # DSV41_HOSTOPT_ENGRAM=1: numpy hash + LUT dequant straight into one reused bf16 buffer (bit-identical, tests/test_hostopt_cpu.py)
            try:
                fr = self._fast_rows()
                cat = fr(self._fast_hash()(X, base, rows=self.phys))
                pos = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1)
                prepared = self.dec.prepare_packed_cat(X.reshape(-1), cat, fr.order, pos)
            except Exception as e:  # the numpy twin must never take a serving round down: the shipped path below gives the same bits (the hash's cache writes are idempotent)
                self._fast_off = True
                print(
                    f"HOSTOPT_ENGRAM: numpy path failed ({e!r}); falling back to the shipped hash / rows path for this runner",
                    flush=True,
                )
            else:
                self.dec.upload_packed_inputs(prepared)
                return
        if m.host_rows is not None:
            hs = m.hasher(X, base, rows=self.phys)
            rows_d = {l: r.reshape(B * n, 1, -1) for l, r in m.host_rows.rows_all(hs, m.engram_ids).items()}
        pos = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1)
        self.dec.set_packed_inputs(X.reshape(-1), rows_d, pos)

    def _feed_ctrl(self, X, base, upload=True):
        """Tokens + positions only (ahead of the first part); the n-gram hash and the rows follow in ``_feed_layer``. ``upload`` False: the
        prefeed wrote this block's ctrl already (DSV41_HOSTLOOP_PREFEED)."""
        if upload:
            B, n = self.B, self.n
            pos = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1)
            self.dec.upload_ctrl(X.reshape(-1), pos)
        self._pend = [X, base, None]

    def _feed_layer(self, lid):
        """Engram rows of layer ``lid`` for the block of the last ``_feed_ctrl`` -> its buffer. The first call of a round runs the n-gram hash (with its
        token-history writes) once for every layer. Same paths and fallbacks as ``_feed``, so the same bits."""
        X, base, hs = self._pend
        m = self.m
        B, n = X.shape
        if hs is None:
            if hostopt.on("ENGRAM") and not getattr(self, "_fast_off", False) and self._fast_rows().usable():
                try:
                    hs = ("fast", self._fast_hash()(X, base, rows=self.phys))
                except Exception as e:  # (same policy as ``_feed``: the shipped path gives the same bits; the hash's cache writes are idempotent)
                    self._fast_off = True
                    print(
                        f"HOSTOPT_ENGRAM: numpy hash failed ({e!r}); shipped hash / rows path for this runner",
                        flush=True,
                    )
            if hs is None:
                hs = ("ship", m.hasher(X, base, rows=self.phys))
            self._pend[2] = hs
        rows_t = None
        if hs[0] == "fast":
            try:
                rows_t = self._fast_rows_l(lid)(hs[1])
            except Exception as e:
                self._fast_off = True
                print(
                    f"HOSTOPT_ENGRAM: numpy rows failed ({e!r}); shipped hash / rows path for this runner", flush=True
                )
                hs = ("ship", m.hasher(X, base, rows=self.phys))
                self._pend[2] = hs
        if rows_t is None:
            rows_t = m.host_rows.rows_all(hs[1], [lid])[lid].reshape(B * n, 1, 1, -1).to(torch.bfloat16)
        self.dec.upload_layer_rows(lid, rows_t)

    def _parts_ok(self):
        """DSV41_HOST1_SPLIT_A applies: host Engram rows, the unchunked v2 path, no feed prefetch (it predicts the packed feed)."""
        return (
            self.verify is None
            and host1.split_a_on()
            and self.m.host_rows is not None
            and not hostopt.on("PREFETCH")
            and self.dec.split_ok()
        )

    def _fast_rows_l(self, lid):
        fr = self.__dict__.setdefault("_frl", {})
        # (DSV41_ENGRAM_NATIVE is read per call: the round A/B harness switches it per arm)
        key = (lid, engram_native.on())
        if key not in fr:
            fr[key] = engram_native.rows(self.m.host_rows, [lid])
        return fr[key]

    def _replay_parts(self, tids):
        """The parts of trace A (or of the mono round) with the rows of each Engram layer uploaded right in front of the part that reads them
        (CQ 0 is in order: an upload enqueued after part i runs after it on the device, while the host already computes the next layer's rows).
        Part 0 is skipped when ``pf_start`` enqueued it already.
        """
        t0 = time.perf_counter()
        if not self.__dict__.pop("_part0_done", False):
            if HTL.ON:
                HTL.mark("p0")
            ttnn.execute_trace(self.md, tids[0], cq_id=0, blocking=False)
            if HTL.ON:
                HTL.mark("p0x")
        t1 = time.perf_counter()
        t2 = None
        for lid, tid in zip(self.cut_ids, tids[1:]):
            self._feed_layer(lid)
            ttnn.execute_trace(self.md, tid, cq_id=0, blocking=False)
            t2 = time.perf_counter() if t2 is None else t2
        st = self.parts_st
        st["n"] += 1
        st["ctrl"] += t1 - t0
        st["rows"] += time.perf_counter() - t1
        st["cut1"] = st.get("cut1", 0.0) + ((t2 or t1) - t1)
        if st["n"] % 1024 == 0:
            # cut 1 = part 0 enqueued -> part 1 enqueued (hash + the first Engram layer's rows + upload): on the device's path where it
            # outlasts part 0 (embedding + layer 0)
            self.log(
                f"HOST1 split A (k={self.k}, {len(tids)} parts): host under the device per round {1e3 * st['rows'] / st['n']:.2f} ms (hash + rows + uploads), "
                f"first enqueue {1e3 * st['ctrl'] / st['n']:.3f} ms, first cut {1e3 * st['cut1'] / st['n']:.3f} ms, over {st['n']} rounds"
            )
            st.update(n=0, ctrl=0.0, rows=0.0, cut1=0.0)

    def _capture_parts(self, staged):
        """Captures the generator ``staged`` as consecutive traces, cut at each of its yields -> the list of trace ids."""
        tids = [ttnn.begin_trace_capture(self.md, cq_id=0)]
        for _ in staged():
            ttnn.end_trace_capture(self.md, tids[-1], cq_id=0)
            tids.append(ttnn.begin_trace_capture(self.md, cq_id=0))
        ttnn.end_trace_capture(self.md, tids[-1], cq_id=0)
        return tids

    def _dev_check(self, dv, X, base):
        """DSV41_DEV_ENGRAM_CHECK=1 (debug): compare the PREVIOUS round's device ids / rows (persistent copies) with the host path's, log mismatches; then compute the host reference of this round."""
        import numpy as np

        from ..upstream.flash.tt.engram_dev import K

        prev = getattr(self, "_dev_prev", None)
        st = self.__dict__.setdefault("_dev_stat", dict(rounds=0, bad_ids=0, bad_rows=0, logged=0))
        if prev is not None:
            ids_h, cat_h, base_p, X_p = prev
            T, ttot = dv.T, dv.TTOT
            try:
                ids_d = (
                    ttnn.to_torch(ttnn.get_device_tensors(dv.ids)[0])
                    .reshape(ttot, 64)[:, : dv.NL * K]
                    .reshape(ttot, dv.NL, K)
                    .numpy()
                )
                bad_t = np.nonzero((ids_d != ids_h.reshape(ttot, dv.NL, K)).any(axis=(1, 2)))[0]
                rows_bad = []
                for r in range(dv.mrows):
                    got = (
                        ttnn.to_torch(ttnn.get_device_tensors(dv.dbg_rows)[r * dv.mcols])
                        .reshape(T, -1)
                        .view(torch.int16)
                        .clone()
                    )
                    want = cat_h[r * T : (r + 1) * T].reshape(T, -1).view(torch.int16).clone()
                    got[got == -32768], want[want == -32768] = 0, 0
                    rows_bad += [r * T + t for t in torch.nonzero((got != want).any(1)).flatten().tolist()]
                st["rounds"] += 1
                st["bad_ids"] += int(len(bad_t) > 0)
                st["bad_rows"] += int(len(rows_bad) > 0)
                if (len(bad_t) or rows_bad) and st["logged"] < 12:
                    st["logged"] += 1
                    t0 = int(bad_t[0]) if len(bad_t) else int(rows_bad[0])
                    self.log(
                        f"DEV_ENGRAM_CHECK k={self.k} MISMATCH round {st['rounds']}: ids bad tokens {bad_t.tolist()[:8]}, rows bad tokens {rows_bad[:8]}; first token {t0} (user {t0 // self.n}, col {t0 % self.n}) "
                        f"base {int(base_p[t0 // self.n])} X {X_p[t0 // self.n].tolist()} ids dev {ids_d[t0].reshape(-1)[:6].tolist()} host {ids_h.reshape(ttot, -1)[t0][:6].tolist()}"
                    )
                if st["rounds"] % 500 == 0:
                    self.log(f"DEV_ENGRAM_CHECK k={self.k}: {st}")
            except Exception as e:  # noqa: BLE001
                self.log(f"DEV_ENGRAM_CHECK failed: {e!r}")
        ids_h = self._fast_hash()(X, base, rows=self.phys)
        cat_h = self._fast_rows()(ids_h).clone()
        self._dev_prev = (np.array(ids_h).copy(), cat_h, base.clone(), X.clone())

    def _fast_hash(self):
        fh = self.__dict__.setdefault("_fhs", {})
        on = engram_native.on()
        if on not in fh:
            fh[on] = engram_native.ngram_hash(self.m.host_rows.engram.hash)
        return fh[on]

    def _fast_rows(self):
        fr = self.__dict__.setdefault("_frs", {})
        on = engram_native.on()
        if on not in fr:
            fr[on] = engram_native.rows(self.m.host_rows, self.m.engram_ids)
        return fr[on]

    def pf_alloc(self):
        """The prefeed's per-mesh-row params buffer [rows * U, 2] int32, allocated with the runner's inputs (before any trace exists)."""
        if getattr(self, "pf_params", None) is None:
            mp = ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols))
            self.pf_params = ttnn.from_torch(
                torch.zeros(self.rows * self.U, 2, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mp,
            )

    def pf_ready(self):
        """True where the prefeed can feed this runner: its params buffer exists, its ctrl is the plain [T, 32] block, split tail."""
        c = getattr(self.dec, "ctrl", None)
        return (
            getattr(self, "pf_params", None) is not None
            and c is not None
            and self.split_tail
            and int(c.shape[-1]) == 32
            and int(c.shape[0]) in (self.B * self.n, self.U * self.n)
        )

    def pf_upload(self, X, base, params, src_pack, U_src, src_runner=None):
        """Before the drafter's event, on CQ 0 behind it: this runner's ctrl (block without drafts, positions), the params, then the
        device copy of the drafts from the drafter's pack ``src_pack`` (hostloop.prefeed_copy). Host tensors of their own, kept: a write
        may still read them after this returns (the next call is a round later)."""
        B, n = self.B, self.n
        hc = self.__dict__.setdefault("_pf_host", {})
        if B * n not in hc:
            mp = ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols))
            c = torch.zeros(B * n, 32, dtype=torch.int32)
            q = torch.zeros(self.rows * self.U, 2, dtype=torch.int32)
            hc[B * n] = (
                c,
                ttnn.from_torch(c, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mp),
                q,
                ttnn.from_torch(q, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mp),
            )
        c, c_h, q, q_h = hc[B * n]
        c[:, 0] = X.reshape(-1).to(torch.int32)
        c[:, 1] = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1).to(torch.int32)
        ttnn.copy_host_to_device_tensor(c_h, self.dec.ctrl)
        if getattr(self, "_pf_q_dev", None) is not q or not torch.equal(q, params):
            # (the params change only with the batch: an unchanged batch skips this write; the buffer holds the last one written)
            q.copy_(params)
            ttnn.copy_host_to_device_tensor(q_h, self.pf_params)
            self._pf_q_dev = q
        tid = (self.m.__dict__.get("_pf_tids") or {}).get((id(src_pack), id(self), id(src_runner)))
        if tid is not None:
            ttnn.execute_trace(self.md, tid, cq_id=0, blocking=False)
        else:
            HLP.prefeed_copy(self.dec.ctrl, src_pack, self.pf_params, self.U, n, U_src)

    def pf_start(self, base, sampled, allow_tail=False):
        """``_round``'s start up to part 0 enqueued, for a block the prefeed wrote: -> True when part 0 is enqueued (then ``_round`` runs
        with ``started``); False leaves the whole start to ``_round``. ``allow_tail`` (KLAG, before the wait): this runner's own drafter tail
        may still be pending; its read-back is collected by ``_resolve_tail`` before ``_round`` (CQ 0 keeps part 0 behind it).
        """
        if (self._tail is not None and not allow_tail) or (sampled and not self.sampled):
            return False
        self._round_start(base, sampled=sampled)
        if not self._parts:
            self._started = True
            return False
        tids = self.tid_a if sampled else self.tid
        if HTL.ON:
            HTL.mark("p0")
        ttnn.execute_trace(self.md, tids[0], cq_id=0, blocking=False)
        if HTL.ON:
            HTL.mark("p0x")
        self._started = True
        self._part0_done = True
        every = int(os.environ.get("DSV41_HOSTLOOP_PREFEED_CHECK", "0"))
        st = self.__dict__.setdefault("pf_st", {"n": 0, "checked": 0, "bad": 0})
        st["n"] += 1
        if every > 0 and st["n"] % every == 0:
            # (the block part 0 read, back to the host behind part 0: compared after the round's own wait)
            devs = ttnn.get_device_tensors(self.dec.ctrl)
            self._pf_chk = [ttnn.from_device(devs[r * self.cols], blocking=False) for r in range(self.rows)]
        return True

    def _pf_check(self, X, base):
        """DSV41_HOSTLOOP_PREFEED_CHECK: the device block of a fed round (read behind part 0) against the host's X / positions."""
        hs = self.__dict__.pop("_pf_chk", None)
        if hs is None:
            return
        B, n = self.B, self.n
        dev = torch.cat([h.to_torch().reshape(-1, 32)[: self.U * n, :2] for h in hs]).to(torch.int32)
        pos = (base.reshape(B, 1) + torch.arange(n).reshape(1, n)).reshape(-1).to(torch.int32)
        ok = torch.equal(dev[:, 0], X.reshape(-1).to(torch.int32)) and torch.equal(dev[:, 1], pos)
        st = self.pf_st
        st["checked"] += 1
        st["bad"] += int(not ok)
        if not ok or st["checked"] % 64 == 0:
            self.log(
                f"HOSTLOOP prefeed check (k={self.k}, U={self.U}): {st['checked']} fed rounds read back, {st['bad']} differ from the host block"
                f"{'' if ok else ' (this one differs)'}; {st['n']} fed rounds"
            )

    def pf_warm(self, pack, U_src):
        """The copy program of (a pack of U_src users -> this runner) compiled by one eager run with the params zeroed (m = 0: nothing is
        written). A capture must find its program in the program cache. -> False where the operands do not fit the program.
        """
        if not self.pf_ready() or not HLP.prefeed_ok(self.dec.ctrl, pack, self.pf_params, self.U, self.n, U_src):
            return False
        hz = self.__dict__.get("_pf_zero")
        if hz is None:
            mp = ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols))
            z = torch.zeros(self.rows * self.U, 2, dtype=torch.int32)
            hz = self._pf_zero = (z, ttnn.from_torch(z, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mp))
        ttnn.copy_host_to_device_tensor(hz[1], self.pf_params)
        self._pf_q_dev = None  # (the device params are zeros now: the next pf_upload writes its params)
        HLP.prefeed_copy(self.dec.ctrl, pack, self.pf_params, self.U, self.n, U_src)
        return True

    def _pf_packs(self):
        return [t[name] for t in self.tr.values() for name in ("pack_b2", "pack_b2m") if t.get(name) is not None]

    def pf_capture(self):
        """DSV41_HOSTLOOP_PREFEED: one tiny trace per (pack of this runner's B2 traces, prepared runner) of the draft copy into that runner's
        ctrl: replaying it costs one trace launch where the eager program dispatch to every device of the mesh cost ~0.2 ms of host time.
        Keyed (id(pack), id(dst), id(src)) in the model; released with this runner's traces. A pair without a trace runs the eager program.
        """
        reg = self.m.__dict__.get("_pf_runners") or []
        if self not in reg or not self.split_tail:
            return
        tids = self.m.__dict__.setdefault("_pf_tids", {})
        n_cap = 0
        # (this runner's packs into every runner, and the packs of runners captured earlier into this one)
        pairs = [(self, pk, dst) for pk in self._pf_packs() for dst in reg]
        pairs += [
            (src, pk, self) for src in reg if src is not self and getattr(src, "tr", None) for pk in src._pf_packs()
        ]
        for src, pk, dst in pairs:
            key = (id(pk), id(dst), id(src))
            if key in tids or not dst.pf_ready():
                continue
            if not dst.pf_warm(pk, src.U):
                continue
            tid = ttnn.begin_trace_capture(self.md, cq_id=0)
            try:
                HLP.prefeed_copy(dst.dec.ctrl, pk, dst.pf_params, dst.U, dst.n, src.U)
            except Exception as e:  # noqa: BLE001
                # (the capture must end before anything else runs on the queue; this pair keeps the eager program)
                ttnn.end_trace_capture(self.md, tid, cq_id=0)
                ttnn.release_trace(self.md, tid)
                self.log(f"HOSTLOOP prefeed: copy trace (U_src={src.U} -> k={dst.k}, U={dst.U}) not captured: {e!r}")
                continue
            ttnn.end_trace_capture(self.md, tid, cq_id=0)
            tids[key] = tid
            n_cap += 1
        ttnn.synchronize_device(self.md)
        if n_cap:
            self.log(f"HOSTLOOP prefeed: {n_cap} copy traces captured (k={self.k}, U={self.U})")
