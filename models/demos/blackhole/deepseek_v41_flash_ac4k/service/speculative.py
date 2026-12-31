# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculative offers, physical row mapping, grammar caps and accepted-token handoff."""

import os
import time
from contextlib import nullcontext

import torch
from loguru import logger

from ..upstream.flash.tt import admit_shadow as AS
from ..upstream.flash.tt import host1, hostopt
from ..upstream.flash.tt import hostloop as HLP
from ..upstream.flash.tt import hostloop_tl as HTL
from ..upstream.flash.tt import lazy_draft as LZ
from ..upstream.flash.tt import specso as SO
from ..upstream.flash.tt import srv292 as SRV
from ..upstream.flash.tt import vllm_state as VS


def _idle_park_on():
    """DSV41_IDLE_POS_NEG=1 (default off; read per call): rows NOT in a verify call that belong to a prompt in progress (the plugin's chunked prefill, ``inprog.parked()``)
    run the verify block at their parked position ``end`` (like the plain decode step, vllm_state.build_decode_inputs), not at position 0. At base 0 the block's
    KV writes land on positions 0..k of that user's ALREADY PREFILLED pages / key slab / ring / Engram row (pone audit-base E2 [M a2b8L0]); at ``end`` they land on
    positions >= end, which the prompt's next prefill window rewrites. Rows of users that are neither live nor in progress keep base 0 (their own idle pages).
    """
    return os.environ.get("DSV41_IDLE_POS_NEG", "0") == "1"


def _prebind_park_on():
    """DSV41_ADMIT_PREBIND_PARK=1 (default off; read per call): a user pre-bound at its APC hit h (pone ``PPrefill.prebind``) and not
    live in a verify call runs the block at h, as ``_idle_park_on`` does for prompts in progress. At base 0 the block's writes land on
    positions 0..k of the user's key slab / pages / ring, which the bind restored and the deferred view rebuild reads; at h they land
    on positions the request's first P chunk rewrites."""
    return os.environ.get("DSV41_ADMIT_PREBIND_PARK", "0") == "1"


def prebound_parked(pp):
    """{physical user: bound position} of the users pone pre-bound that have not run a chunk yet (``pp``: PPrefill or None)"""
    out = {}
    for u in list(getattr(pp, "_prebound", {}) or {}):
        pos = pp.position(u)
        if pos is not None:
            out[int(u)] = int(pos)
    return out


def park_idle_rows(base, live_rows, parked, row_of=None):
    """In place: base[row] = parked end for every in-progress user whose runner row is not live in this call. ``live_rows``: runner rows in the call; ``parked``:
    {physical user: end}; ``row_of``: {physical user: runner row} of a bucket runner (None = identity). -> list of (user, row, end) parked.
    """
    out = []
    live = {int(r) for r in live_rows}
    for p, end in (parked or {}).items():
        r = int(p) if row_of is None else row_of.get(int(p))
        if r is None or r in live or r >= int(base.shape[0]):
            continue
        base[r] = int(end)
        out.append((int(p), r, int(end)))
    return out


class SpeculativeDecoding:
    """Bind the live rows to a runner and preserve the scheduler's logical row order."""

    def _active_verify(self, users):
        verify = self.m.ac4k_verify
        return nullcontext() if verify is None else verify.active_users(users)

    def _park_idle(self, base, live, row_of=None):
        """Retain the write frontier of prefilled or pre-bound users outside this block."""
        parked = self.inprog.parked() if _idle_park_on() and self.inprog is not None else {}
        if _prebind_park_on():
            parked = {**parked, **prebound_parked(self.pp)}
        if parked:
            park_idle_rows(base, live, parked, row_of)

    def _sampling_rows(self, params, rows, runner, width, batch):
        """Use the same logical-to-physical mapping for direct and pre-fed blocks."""
        if params is not None:
            temperature, top_k, top_p, _ = VS.row_sampling(params, width)
            hot = [(i, p, r) for i, p, _, r in rows if not VS.row_is_greedy(temperature[i], top_k[i])]
            if hot:
                if runner.samp is None:
                    # Prefeed declines the hint. The actual submission raises.
                    return None, len(hot)
                temps, ks, ps, gens = [0.0] * batch, [0] * batch, [1.0] * batch, [self.rng] * batch
                for i, user, row in hot:
                    temps[row], ks[row], ps[row] = temperature[i], top_k[i], top_p[i]
                    gens[row] = self._gen_for(user)
                return dict(temperature=temps, top_k=ks, top_p=ps, gens=gens), len(hot)
        if rows and runner.split_tail and runner.samp is not None and SRV.gsplit_on():
            return SRV.greedy_cfg(self, batch), 0
        return None, 0

    def _spec_runners(self):
        """every SpecRunner of the launch (the adaptive set, or the one fixed-k runner)."""
        return self.spec.all_runners() if self.spec_adapt is not None else [self.spec]

    def _bucket_runners(self):
        """every runner of the decode buckets: the legacy one-runner buckets and the load-based adaptive sets."""
        return list(self.spec_buckets.values()) + [
            r for Ub in sorted(self.spec_bucket_sets) for r in self.spec_bucket_sets[Ub].values()
        ]

    def _load_bucket(self):
        """users per mesh row of the trace the next round runs in (None = the full trace): the smallest load-based bucket that covers the live users."""
        if not self.spec_bucket_sets:
            return None
        sw = os.environ.get("DSV41_LOAD_TRACES_FILE")
        if sw:  # live switch (A/B of the two modes inside one boot): a file holding 0 forces the full trace, anything else / a missing file = the load-based pick
            try:
                with open(sw) as f_:
                    if f_.read().strip() == "0":
                        return None
            except OSError:
                pass
        need = VS.pick_bucket(self.slots.users_needed(self.U), sorted(self.spec_bucket_sets) + [self.U])
        return need if need < self.U else None

    def _fresh_rows_via_spec(self, tokens, start_pos, args, kwargs):
        """The first decode step after a prefill, when no row of the step carries a draft (the plugin's narrow ``[B, 1]`` decode: a whole wave of new requests): the rows are stepped by the
        speculative runner's forced single-token round instead of the plain decode trace, so that the drafter is seeded from the prefill's taps (a few tens of ms, ``_spec_seed_taps``) and the
        round drafts the next tokens: a plain step would leave the drafter without the stream rows of the position it fed (no taps), and the next ``propose_draft_tokens`` would replay the
        prompt tail through the verify trace (seconds). The round commits exactly one token per row (accept count forced to 0): the same result as the plain step. -> the plain step's output
        ``[W, 1]`` int32, or None when the step is not of that kind (ordinary decode of rows that are not fresh, host sampling, rows beyond the speculative range).
        """
        sp = kwargs.get("sampling_params")
        if args or sp is None or self.m.sink.taps is None:
            return None
        W = int(tokens.shape[0])
        remap = kwargs.get("slot_remap")  # (applied by ``_spec_verify`` / the plain step; only looked through here)
        phys = self.slots.phys if remap is None else [self.slots.phys[int(r)] for r in remap]
        rows = []
        for i in range(W):
            pos = int(start_pos[i])
            if pos < 0:
                continue
            p = phys[i]
            if (
                p not in self.slots.live
                or not bool(self.spec_ok[p])
                or bool(self.spec_has[p])
                or int(self.book.n[p]) != pos
                or self.m.tap_n.get(p) != pos
            ):
                return None
            rows.append(i)
        if not rows:
            return None
        K = self.spec.k
        block = torch.zeros(W, K + 1, dtype=tokens.dtype)
        block[:, 0] = tokens.reshape(W, -1)[:, 0]
        out = self._spec_verify(
            block,
            torch.as_tensor(start_pos).reshape(W, 1),
            num_valid_drafts=torch.zeros(W, dtype=torch.int32),
            spec_mode="argmax_ids",
            slot_remap=kwargs.get("slot_remap"),
            sampling_params=sp,
        )
        return out.argmax_ids[:, :1].to(torch.int32).reshape(W, 1)

    def _stash_conf(self, rows):
        """keep the draft head's acceptance probabilities [B, 5] (``conf_final`` of the seeding) of the drafts just stored for the physical slots ``rows`` (the adaptive choice of the next round reads them)."""
        if self.spec_adapt is not None and getattr(self.spec, "conf_final", None) is not None:
            self.spec_conf[rows] = self.spec.conf_final[rows].float()

    def _spec_seed_taps(self, need, draft=True):
        """Seed the drafter of the users ``need`` {model user: the token fed now} from the taps their PREFILL left (tt/prefill_taps.py): the drafter's ring rows of the last 128 prompt
        positions are computed eagerly from the stream means the prefill captured at layers 37-39, and the first 5 drafts are drafted from them (``SpecRunner.seed_from_prefill``): a few
        tens of ms, whatever the number of rows, no verify round. Only for users whose prompt is exactly what the stash holds (no token committed since the prefill). -> False (nothing
        done) when some user of ``need`` has no valid taps: the caller replays instead."""
        B, K = self.B, self.spec.k
        lens = torch.zeros(B, dtype=torch.long)
        first = torch.zeros(B, dtype=torch.long)
        for p, tok in need.items():
            n = int(self.book.n[p])
            if n <= 0 or self.m.tap_n.get(p) != n:
                logger.info(
                    f"DSV4.1 spec seeding: no valid prefill taps for user {p} (history {n}, taps hold {self.m.tap_n.get(p)}): replay"
                )
                return False
            lens[p], first[p] = n, int(tok)
        users = sorted(need)
        if not self.spec.taps_ready(lens, users):
            logger.info("DSV4.1 spec seeding: the speculative runner has no prefill taps: replay")
            return False
        t0 = time.perf_counter()
        self.spec.seed_from_prefill(lens, first, users, draft=draft)
        act = torch.tensor(users, dtype=torch.long)
        if draft:
            self.spec_drafts[act] = self.spec.d_final[act, :K].to(torch.int32)
            self._stash_conf(act)
            self.spec_has[act] = True
        self.spec_last[act] = first[act]
        logger.info(
            f"DSV4.1 spec seeding of {len(users)} rows from the prefill taps took {time.perf_counter() - t0:.3f} s"
        )
        return True

    def _replay_hits_images(self, items):
        """True when the replay of the last 128 tokens of some user of ``items`` [(user, context length, fed token)] would run over image positions."""
        for p, pos, _ in items:
            vs = self.vbook.get(p)
            if vs is not None and bool((vs.types[max(0, pos - 130) : pos] >= 0).any()):
                return True
        return False

    def _grammar_for_runner(self, block, runner, rows, nv_l, B, n):
        """The plugin's packed mask block [W, n_plugin, 4040] -> the runner's int32 [B * n, 4040] (row ``r * n + j``), or None when no live row is restricted.
        M1: a restricted row must carry no drafts (nv = 0: the round commits the masked sample of column 0 only; the device mask applies at column 0).
        M2 (DSV41_STRUCTURED_M2=1): per-position masks, a restricted row may carry drafts; columns j = the grammar state after j drafts.
        """
        from ..upstream.flash.tt import grammar_mask as GM

        if not getattr(runner, "mask_on", False):
            raise ValueError(
                "grammar_bitmask on a verify call, but DSV41_STRUCTURED_SPEC is off / the runner has no mask buffer"
            )
        live = [x[0] for x in rows]
        if not GM.has_structured_row(block, live):
            return None
        m2 = os.environ.get("DSV41_STRUCTURED_M2", "0") == "1"
        if not m2:
            for i in live:
                if bool((block[i, 0] != GM.ALL_ONES).any()) and int(nv_l[i]) != 0:
                    raise ValueError(f"row {i}: a structured row offered {nv_l[i]} drafts (M1 verifies it with none)")
        return GM.permute_to_runner(block, [(x[0], x[3]) for x in rows], B, n, kv=n - 1, column0_only=not m2)

    def _spec_seed(self, toks_B, lens_B, active_B, first):
        """After a (whole-batch) prefill: seed the drafter of EVERY active row (new requests and re-prefilled live ones: ``SpecRunner.seed``, from the prefill taps) and keep its first proposal.
        Idle rows get one dummy token."""
        with self._active_verify(active_B.nonzero().flatten().tolist()):
            K = self.spec.k
            tokens, lens, firstB = toks_B.clone(), lens_B.clone(), first.clone().long()
            idle = ~active_B
            tokens[idle] = 0
            lens[idle] = 1
            firstB[idle] = 0
            firstB[firstB < 0] = 0
            t0 = time.perf_counter()
            self.spec.seed(tokens, lens, firstB)  # compile + trace capture on first use after every release
            for b_ in self._bucket_runners():  # the bucket runners are compiled (init): only the capture, which executes nothing, with the post-seeding compressor state as the restore point
                b_.snaps = b_.dec.snapshot_states()
                b_.capture_trace()
            d = self.spec.d_final
            act = active_B.nonzero().reshape(-1)
            self.spec_drafts[act] = d[act, :K].to(torch.int32)
            self._stash_conf(act)
            self.spec_last[act] = firstB[act]
            self.spec_has[act] = True
            self.spec_has[idle.nonzero().reshape(-1)] = False
            bad = int((self.spec.dev_first[act] != firstB[act]).sum())
            logger.info(
                f"DSV4.1 spec seeding of {len(act)} rows took {time.perf_counter() - t0:.2f} s (replayed first token != prefill first token on {bad} rows)"
            )

    def _spec_seed_active(self, items, need=None, draft=True):
        """Interleaved prefill + speculative decode: seed the drafter at the FIRST verify round of a request. ``need`` {model user: token fed now}: the rows that need seeding; they are seeded
        from their prefill's taps (``_spec_seed_taps``) when those are valid. Otherwise (a reseed after a draftless step / a mismatch: no taps for the current context) ``items`` [(model user,
        position of the fed token, the token fed now)] of every row of the step: the prompt / history of each (``TokenBook``) is replayed through the captured verify trace (last 128 tokens,
        forced accepts: idempotent for the users that already decode, which keeps their state; idle rows replay one dummy token), and the proposals of the replay are kept (a few seconds).
        """
        with self._active_verify((p for p, _, _ in items)):
            hostopt.PF.bump()
            self._resolve_tail()
            if need and self._spec_seed_taps(need, draft):
                return
            if self.vbook is not None and self._replay_hits_images(items):
                # the replay embeds token ids: a live user whose last 128 positions hold image tokens would get its state overwritten with the image placeholder's embeddings. The rows that
                # needed seeding decode plain instead (no drafts), everything else is left untouched.
                logger.warning(
                    f"DSV4.1 spec seeding: a replay would cross image tokens of a live request: users {sorted(need or {})} decode without drafts"
                )
                for p in need or {}:
                    self.spec_ok[p] = False
                    self.spec_has[p] = False
                return
            B, K = self.B, self.spec.k
            L = max(pos for _, pos, _ in items)
            tokens = torch.zeros(B, max(L, 1), dtype=torch.long)
            lens = torch.ones(B, dtype=torch.long)
            first = torch.zeros(B, dtype=torch.long)
            for p, pos, tok in items:
                ctx = self.book.context(p)
                assert int(ctx.numel()) == pos, (
                    f"user {p}: {int(ctx.numel())} tokens in the history, verify position {pos}"
                )
                tokens[p, :pos] = ctx
                lens[p] = pos
                first[p] = tok
            t0 = time.perf_counter()
            self.spec.seed(tokens, lens, first)
            d = self.spec.d_final
            act = torch.tensor([p for p, _, _ in items], dtype=torch.long)
            self.spec_drafts[act] = d[act, :K].to(torch.int32)
            self._stash_conf(act)
            self.spec_last[act] = first[act]
            self.spec_has[act] = True
            logger.info(
                f"DSV4.1 spec seeding of {len(items)} rows (interleaved prefill) took {time.perf_counter() - t0:.2f} s"
            )

    def _spec_verify(
        self,
        tokens,
        start_pos,
        num_valid_drafts=None,
        accepted_counts=None,
        spec_mode=None,
        slot_remap=None,
        sampling_params=None,
        grammar_bitmask=None,
        **kwargs,
    ):
        def dispatch(remap):
            return self._run_verification(
                tokens,
                start_pos,
                num_valid_drafts,
                accepted_counts,
                spec_mode,
                remap,
                sampling_params,
                grammar_bitmask,
                **kwargs,
            )

        verify = self.m.ac4k_verify
        if verify is None:
            return dispatch(slot_remap)
        from ..draft.transfer import proposal_transfer

        if slot_remap is not None:
            self.slots.apply_remap(slot_remap)
        starts = start_pos.reshape(tokens.shape[0], -1)[:, 0].tolist()
        counts = num_valid_drafts.reshape(-1).tolist()
        live = [
            (i, self.slots.phys[i], pos, nv) for i, (pos, nv) in enumerate(zip(starts, counts, strict=True)) if pos >= 0
        ]
        users = [row[1] for row in live]
        drafts = [row[3] for row in live]
        shortened = {}
        with proposal_transfer(self, users, drafts, structured=grammar_bitmask is not None):
            lazy = getattr(self, "_lazy_users", ())
            chosen = getattr(self, "_lazy_kk", None)
            for j, (i, p, pos, nv) in enumerate(live):
                if p in lazy:
                    effective = LZ.effective_nv([nv], self.spec.k if chosen is None else chosen)[0]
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

    def _run_verification(
        self,
        tokens,
        start_pos,
        num_valid_drafts=None,
        accepted_counts=None,
        spec_mode=None,
        slot_remap=None,
        sampling_params=None,
        grammar_bitmask=None,
        **kwargs,
    ):
        from vllm_tt_plugin.spec_decode import VerifyOutput

        self._resolve_tail()  # (DSV41_SPLIT_TAIL: drafts of the previous lazy round, normally collected by propose_draft_tokens already)
        t_enter = time.perf_counter()
        if HTL.ON:
            HTL.mark("sv")
        if spec_mode != "argmax_ids":
            raise ValueError(f"DSV4.1 verifies in argmax_ids mode only, got {spec_mode!r}")
        if slot_remap is not None:
            self.slots.apply_remap(slot_remap)
        pf = self.__dict__.pop("_pf_ready", None)
        if pf is not None and not (
            pf["tokens"] is tokens and pf["start_pos"] is start_pos and slot_remap is None and grammar_bitmask is None
        ):
            pf = None  # (not the call the prefeed was built for: the stock path below; its upload rewrites the prefed ctrl)
        if pf is not None:
            # DSV41_HOSTLOOP_PREFEED: the block of the chosen k was built before the drafter's event and its ctrl is on the device (drafts copied
            # there by the device); part 0 goes first, the host's own copy of the block (drafts from the read-back) follows under it
            W, n, K, kv, B, Ub = pf["W"], pf["n"], self.spec.k, pf["kv"], pf["B"], pf["Ub"]
            runner, base_runner, row_of = pf["runner"], pf["base_runner"], pf["row_of"]
            X, base, force, rows, nv_l, trimmed, cfg = (
                pf["X"],
                pf["base"],
                pf["force"],
                pf["rows"],
                pf["nv_l"],
                pf["trimmed"],
                pf["cfg"],
            )
            tokens, lz_users, lazy_kk = pf["tokens_n"], pf["lz_users"], pf["lazy_kk"]
            self._lazy_users, self._lazy_kk = set(), None
            so_prov = so_pre = None  # (a structured round never takes the prefeed)
            if host1.GC.active and (self.m.ac4k_verify is None or cfg is not None):
                host1.GC.pre_round(self.m)
            started = pf["started"] if "started" in pf else runner.pf_start(base, cfg is not None)
            if lazy_kk is not None:
                HLP.fill_block(X, [x for x in rows if x[1] in lz_users], self.spec_drafts, nv_l, n)
            if pf["hot"]:
                self.spec_stats["sampled_rows"] = self.spec_stats.get("sampled_rows", 0) + pf["hot"]
            gpk = None
            runner._prefed = True
            self.spec_stats["prefeed"] = self.spec_stats.get("prefeed", 0) + 1
            self.spec_stats["prefeed_part0"] = self.spec_stats.get("prefeed_part0", 0) + int(started)
            if self.spec_stats["prefeed"] % 1024 == 0:
                ss_ = self.spec_stats
                logger.info(
                    f"DSV4.1 prefeed (cumulative): {ss_['prefeed']} fed rounds, part 0 enqueued early in {ss_.get('prefeed_part0', 0)}, "
                    f"k moved off the fed one {ss_.get('prefeed_miss', 0)} times, KLAG choices {ss_.get('klag', 0)}, "
                    f"rounds not fed (host late) {ss_.get('prefeed_skipped', 0)}, wait EMA {getattr(self, '_pf_wait_ema', 0.0) or 0.0:.2f} ms, "
                    f"feed cost EMA {getattr(self, '_pf_cost_ema', 0.0) or 0.0:.2f} ms"
                )
        else:
            W, n = int(tokens.shape[0]), int(tokens.shape[1])
            K = self.spec.k
            if n != K + 1:
                raise ValueError(f"verify block width {n} != 1 + K ({1 + K})")
            vpre = HLP.on("VPRE")
            nv_l = num_valid_drafts.reshape(-1).tolist()
            sp_l = start_pos.reshape(W, -1)[:, 0].tolist()
            lz_users, self._lazy_users = getattr(self, "_lazy_users", set()), set()
            lazy_kk, self._lazy_kk = getattr(self, "_lazy_kk", None), None
            if lz_users:
                if lazy_kk is None:
                    lazy_kk = self.spec.k
                # (the scheduler counted K placeholder drafts for these users; the round verifies the k chosen at entry)
                if vpre:  # (LZ.effective_nv inline)
                    kk_, ph_ = int(lazy_kk), self.slots.phys
                    nv_l = [
                        (min(int(x), kk_) if int(x) > 0 else 0) if ph_[i] in lz_users else x for i, x in enumerate(nv_l)
                    ]
                else:
                    nv_l = [
                        LZ.effective_nv([x], lazy_kk)[0] if self.slots.phys[i] in lz_users else x
                        for i, x in enumerate(nv_l)
                    ]
            else:
                lazy_kk = None
            base_runner = self.spec
            kv = K  # drafts verified by this round
            if self.spec_adapt is not None:
                # adaptive verification length: the block the plugin built is [W, 1 + K] (K = the largest candidate), the offered rows carry the k that ``propose_draft_tokens`` chose (batch-uniform); the
                # runner of k verifies the first k + 1 columns and the plugin walks its accept trimmed to the width answered (argmax_ids of width k + 1)
                kv, base_runner = self.spec.runner_for(max([nv for nv, pos in zip(nv_l, sp_l) if pos >= 0] or [0]))
                n = kv + 1
                tokens = tokens[:, :n]
            runner, Ub = base_runner, self.U
            if self.spec_buckets:
                need = VS.pick_bucket(self.slots.users_needed(self.U), sorted(self.spec_buckets) + [self.U])
                if need < self.U:
                    runner, Ub = self.spec_buckets[need], need
            elif self.spec_bucket_sets:
                need = self._load_bucket()
                if need is not None:
                    rs_ = self.spec_bucket_sets[need]
                    from ..upstream.flash.tt.spec_adapt import bucket_route

                    kb = bucket_route(rs_, kv)
                    if kb is None:
                        # the block was offered at a k the bucket does not hold (propose_draft_tokens ran on the full trace with more users live; the live set has shrunk into the bucket since): this round runs on the
                        # full trace, which has every k. The offered drafts are intact (no truncation, no engine error).
                        if not getattr(self, "_bucket_reroute_logged", False):
                            self._bucket_reroute_logged = True
                            logger.warning(
                                f"DSV4.1 load traces: block k={kv} is longer than the runners of bucket B'={VS.MESH_ROWS * need} (k in {sorted(rs_)}): the round runs on the full trace (logged once)"
                            )
                        self.bucket_reroutes = getattr(self, "bucket_reroutes", 0) + 1
                    else:
                        if (
                            kb != kv
                        ):  # a shorter block: padded up to the bucket's runner (a pad draft is only accepted when it equals the target's own token)
                            kv = kb
                            n = kv + 1
                            tokens = (
                                tokens[:, :n]
                                if tokens.shape[1] >= n
                                else torch.nn.functional.pad(tokens, (0, n - tokens.shape[1]))
                            )
                        runner, Ub = rs_[kv], need
            B = VS.MESH_ROWS * Ub if runner is not base_runner else self.B
            row_of = None if runner is base_runner else {int(q): r for r, q in enumerate(runner.phys.tolist())}
            X = torch.zeros(B, n, dtype=torch.long)
            base = torch.zeros(B, dtype=torch.long)
            force = torch.zeros(B)  # idle users: commit nothing beyond the (dummy) first token
            rows = []
            tok0 = tokens[:, 0].tolist()
            for i in range(W):
                pos = sp_l[i]
                if pos < 0:
                    continue
                p = self.slots.phys[i]
                if p not in self.slots.live:
                    raise RuntimeError(f"verify of logical slot {i} (user {p}) that was never prefilled")
                nv = int(nv_l[i])
                if self.spec_adapt is None:
                    if nv not in (0, K):
                        raise ValueError(
                            f"row {i}: {nv} valid drafts of {K}: the device round verifies all K or forces 0 accepted"
                        )
                elif nv > kv:
                    raise ValueError(f"row {i}: {nv} valid drafts of a block verified at k={kv}")
                rows.append((i, p, pos, p if row_of is None else row_of[p], nv))
            rt_ = None
            if rows and vpre:  # (one index tensor: logical row, runner row, position, valid drafts)
                rt_ = torch.tensor([(x[0], x[3], x[2], x[4]) for x in rows], dtype=torch.long)
                X[rt_[:, 1]] = tokens[rt_[:, 0]].long().clamp(min=0)
                base[rt_[:, 1]] = rt_[:, 2]
                force[rt_[:, 1]] = torch.where(rt_[:, 3] > 0, -1.0, 0.0)
            elif rows:
                ii, rr = torch.tensor([x[0] for x in rows]), torch.tensor([x[3] for x in rows])
                X[rr] = tokens[ii].long().clamp(min=0)
                base[rr] = torch.tensor([x[2] for x in rows])
                force[rr] = torch.tensor([-1.0 if x[4] > 0 else 0.0 for x in rows])
            self._park_idle(base, (r[3] for r in rows), row_of)
            if lazy_kk is not None:
                (HLP.fill_block if vpre or HLP.on("FILL") else LZ.fill_block)(
                    X, [x[:4] for x in rows if x[1] in lz_users], self.spec_drafts, nv_l, n
                )
            trimmed = [
                (x[1], x[4]) for x in rows if 0 < x[4] < kv
            ]  # (user, valid drafts): a row whose offer the scheduler cut (context room): natural accept, X beyond nv is the plugin's filler
            rows = [x[:4] for x in rows]
            ok_l, has_l = self.spec_ok.tolist(), self.spec_has.tolist()
            need_ = {p: int(tok0[i]) for i, p, pos, _ in rows if ok_l[p] and not has_l[p]}
            if AS.TL:
                AS.tl_mark("sv_enter", t_enter)
            if need_:
                self._spec_seed_active(
                    [(p, pos, int(tok0[i])) for i, p, pos, _ in rows], need_, draft=False
                )  # (safety net: propose_draft_tokens seeds before a request's first verify; the round below drafts, so from the taps only the ring rows are written)
                if AS.TL:
                    AS.tl_mark("sv_seeded")
            cfg, hot = self._sampling_rows(sampling_params, rows, runner, W, B)
            if hot and cfg is None:
                raise ValueError(
                    "temperature > 0 needs the in-trace sampler (DSV41_INTRACE_SAMPLE=1, the default); max_device_top_k=1 selects host sampling otherwise"
                )
            if hot:
                self.spec_stats["sampled_rows"] = self.spec_stats.get("sampled_rows", 0) + hot
            elif cfg is not None:
                self.spec_stats["gsplit_rounds"] = self.spec_stats.get("gsplit_rounds", 0) + 1
            if os.environ.get("DSV41_VLLM_SPEC_LOG_ROUNDS") == "1":
                logger.info(
                    f"SPECROUND k={kv} n={n} bucket={runner.bucket_for(int(base.max()) + n + 1) if hasattr(runner, 'bucket_for') else None} "
                    f"rows(logical,user,pos,runner_row,nv)={[(i, p, pos, r, nv_l[i]) for i, p, pos, r in [x[:4] for x in rows]]} force={force.tolist()} base={base.tolist()} X={X.tolist()}"
                )
            gpk = None
            so_prov = grammar_bitmask if SO.is_provider(grammar_bitmask) else None
            so_pre = None
            if so_prov is not None:
                gpk, so_pre = self._specso_plan(so_prov, runner, rows, X, nv_l, B, n)
            elif grammar_bitmask is not None:
                t_gm = time.perf_counter()
                gpk = self._grammar_for_runner(grammar_bitmask, runner, rows, nv_l, B, n)
                if gpk is not None:
                    self.spec_stats["masked_rounds"] = self.spec_stats.get("masked_rounds", 0) + 1
                    self.spec_stats["perm_ms"] = self.spec_stats.get("perm_ms", 0.0) + 1e3 * (
                        time.perf_counter() - t_gm
                    )
            if host1.GC.active and (self.m.ac4k_verify is None or cfg is not None or gpk is not None):
                host1.GC.pre_round(self.m)  # Keep a collection pause out of adaptive K selection.
        t0 = time.perf_counter()
        runner.sample_cfg = cfg  # None = greedy rows (the traced sampler then holds / gets greedy parameters)
        if (
            getattr(runner.dec, "cap", None) is not None
        ):  # a row whose offer was cut (0 < nv < kv): never accept the filler beyond its valid drafts (no reseed of the drafter afterwards)
            cut = [(x[3], int(nv_l[x[0]])) for x in rows if 0 < int(nv_l[x[0]]) < kv]
            if cut:
                cap = torch.full((B,), 99.0)
                for r_, nv_ in cut:
                    cap[r_] = float(nv_)
                runner.accept_cap = cap
            else:
                runner.accept_cap = None
        if so_pre:
            runner.accept_cap = SO.merge_caps(runner.accept_cap, so_pre, rows, B)
        runner.grammar_packed = gpk  # None = the unmasked rounds; else the masked trace S (DSV41_STRUCTURED_SPEC=1)
        try:
            a, mm, d = runner._round(X, base, force, lazy_tail=runner.split_tail)
        finally:
            runner.sample_cfg = None
            runner.grammar_packed = None
        t1 = time.perf_counter()
        lazy = (
            d is None
        )  # (split tail: a / mm are in, the drafter of trace B2 still runs: its drafts / confidences are collected by ``_resolve_tail``)
        if lazy:
            self._tail_pending = dict(
                runner=runner,
                kv=kv,
                t0=t0,
                t1=t1,
                ms=host1.GC.round_ms(t0, t1),
                bucket=None if runner is base_runner else Ub,
                pp=None if not rows else torch.tensor([x[1] for x in rows]),
                rr=None if not rows else torch.tensor([x[3] for x in rows]),
            )
        elif self.spec_adapt is not None:
            self.spec.note_round(kv, host1.GC.round_ms(t0, t1), bucket=None if runner is base_runner else Ub)
        self.timing["decode"] = t1 - t0
        self._calls["decode"] += 1
        if rows:
            pp, rr = torch.tensor([x[1] for x in rows]), torch.tensor([x[3] for x in rows])
            pos_t, m_t = torch.tensor([x[2] for x in rows]), mm[rr].long()
            if os.environ.get("DSV41_VLLM_SPEC_LOG_ROUNDS") == "1":
                logger.info(
                    f"SPECROUND result accepted={m_t.tolist()} next_tokens={a[rr, m_t].tolist()} first_argmax={a[rr, 0].tolist()}"
                )
            if int((pos_t + m_t).max()) >= self.book.tok.shape[1]:
                raise ValueError(
                    f"position {int((pos_t + m_t).max())} exceeds the history capacity {self.book.tok.shape[1]}"
                )
            for j in range(n):  # fed to the model: the committed token and the accepted drafts
                sel = m_t >= j
                if bool(sel.any()):
                    self.book.tok[pp[sel], pos_t[sel] + j] = X[rr[sel], j].to(torch.int32)
            self.book.n[pp] = pos_t + m_t + 1
            self._apc_dec_poll(pp.tolist())
            if not lazy:
                self.spec_drafts[pp] = d[rr, :K].to(torch.int32)
            if self.spec_adapt is not None:
                if not lazy and runner.conf is not None:
                    self.spec_conf[pp] = runner.conf[rr].float()
                for (
                    p_,
                    nv_,
                ) in trimmed:  # a device accept beyond the offered count (a filler token equal to the model's choice) would leave the drafter ahead of the plugin: reseed that row
                    if int(mm[p_ if row_of is None else row_of[p_]]) > nv_:
                        logger.warning(
                            f"DSV4.1 spec: user {p_} accepted {int(mm[p_])} > offered {nv_} drafts: reseeding"
                        )
                        self.spec_has[p_] = False
            self.spec_last[pp] = a[rr, m_t]
            self.spec_has[pp] = self.spec_ok[pp]
            self.spec_stats["accepted"] += int(m_t.sum())
            ver = force[rr] < 0  # a verified row (not the forced single-token first round of a request)
            self.spec_stats["acc_verified"] = self.spec_stats.get("acc_verified", 0) + int(m_t[ver].sum())
            self.spec_stats["rows_verified"] = self.spec_stats.get("rows_verified", 0) + int(ver.sum())
        self.spec_stats["rounds"] += 1
        self.spec_stats["rows"] += len(rows)
        st = self._sstat_dict()
        st["n"] += 1
        st["t"] += t1 - t0
        if os.environ.get("DSV41_QW292_STATS", "0") == "1":
            # per-trace round time and live rows (diagnostics): key (users per mesh row of the trace, k)
            bk_ = st.setdefault("qw", {}).setdefault((Ub, kv), [0, 0.0, 0])
            bk_[0] += 1
            bk_[1] += t1 - t0
            bk_[2] += len(rows)
        st["pre"] += t0 - t_enter
        if st["p1"] is not None and t_enter - st["p1"] < 2.0:
            st["pv"] += t_enter - st["p1"]
        if st["last"] is not None and t0 - st["last"] < 2.0:
            st["g"] += t0 - st["last"]
        st["last"] = t1
        every = int(os.environ.get("DSV41_VLLM_STATS_EVERY", "256"))
        if every > 0 and st["n"] % every == 0:
            ss = self.spec_stats
            logger.info(
                f"DSV4.1 spec stats over {st['n']} rounds: round {1e3 * st['t'] / st['n']:.1f} ms, between rounds {1e3 * st['g'] / st['n']:.1f} ms (adapter: verify pre {1e3 * st['pre'] / st['n']:.2f} + post {1e3 * st['post'] / st['n']:.2f}, propose {1e3 * st['prop'] / st['n']:.2f} ms per round; plugin: verify-return -> propose {1e3 * st['rp'] / st['n']:.2f}, propose-end -> next verify {1e3 * st['pv'] / st['n']:.2f} ms per round), "
                f"{ss['accepted'] / max(ss['rows'], 1):.2f} accepted drafts per row-round, {ss.get('acc_verified', 0) / max(ss.get('rows_verified', 0), 1):.3f} per VERIFIED row-round ({ss.get('rows_verified', 0)} of {ss['rows']} row-rounds; the others are the forced single-token first round of a request) (k={K if self.spec_adapt is None else 'adaptive k rounds ' + str(dict(sorted(self.spec.k_hist.items(), key=lambda kv_: str(kv_[0])))) + ' chosen ' + str(dict(sorted(self.choose_hist.items(), key=lambda kv_: str(kv_[0]))))}; cumulative since start; rounds per bucket {dict(self.spec_bucket_calls)}; sampled rows {ss.get('sampled_rows', 0)}, masked (grammar) rounds {ss.get('masked_rounds', 0)}"
                + (f", greedy split rounds {ss['gsplit_rounds']}" if ss.get("gsplit_rounds") else "")
                + ")"
            )
            if ss.get("tail_resolved"):
                logger.info(
                    f"DSV4.1 split tail (cumulative): {ss['tail_resolved']} lazy rounds, host waited for the drafter {ss.get('tail_waited_ms', 0.0) / ss['tail_resolved']:.2f} ms per round (drafter estimate {getattr(self, '_drafter_ms', None)} ms)"
                )
            if hostopt.on("PREFETCH"):
                pfs = hostopt.PF.st
                logger.info(
                    f"DSV4.1 feed prefetch (cumulative): submitted {pfs['submit']}, hit {pfs['hit']}, miss {pfs['miss']}, stale {pfs['stale']}, skipped {pfs['skipped']}, errors {pfs['err']}; "
                    f"helper {pfs['job_ms'] / max(pfs['submit'], 1):.2f} ms per job, round thread waited {pfs['wait_ms'] / max(pfs['submit'], 1):.3f} ms per job"
                )
            if st.get("qw"):
                logger.info(
                    "DSV4.1 qw292 rounds per trace (Ub, k): "
                    + "; ".join(
                        f"{u_},{k_}: {n_} rounds {1e3 * t_ / n_:.2f} ms {r_ / n_:.2f} live rows"
                        for (u_, k_), (n_, t_, r_) in sorted(st["qw"].items())
                    )
                )
                st["qw"] = {}
            st.update(n=0, t=0.0, g=0.0, pre=0.0, post=0.0, prop=0.0, rp=0.0, pv=0.0)
            if ss.get("masked_rounds"):
                ms = [getattr(r.dec, "mask_stats", None) for r in self._spec_runners() + self._bucket_runners()]
                ms = [m for m in ms if m]
                tot = (
                    {k: sum(m[k] for m in ms) for k in ("calls", "skipped", "partial", "full", "shards", "ms")}
                    if ms
                    else {}
                )
                if tot.get("calls"):
                    logger.info(
                        f"DSV4.1 grammar mask (cumulative): {ss['masked_rounds']} masked rounds, permute {ss.get('perm_ms', 0.0) / ss['masked_rounds']:.2f} ms/round, "
                        f"draft masks (DSV41_SPECSO, under trace A) {ss.get('so_ms', 0.0) / max(ss.get('so_rounds', 0), 1):.2f} ms/round, upload {tot['ms'] / tot['calls']:.2f} ms/round "
                        f"(unchanged-skipped {tot['skipped']}, partial {tot['partial']}, full {tot['full']}; device shards written {tot['shards'] / tot['calls']:.1f} per round of {int(os.environ.get('DSV41_MASK_SHARDS', '32'))}; mode {os.environ.get('DSV41_MASK_UPLOAD', 'diff')})"
                    )
        out = torch.zeros(W, n, dtype=torch.int32)
        if rows:
            out[torch.tensor([x[0] for x in rows])] = a.to(torch.int32)[rr]
        self.spec_bucket_calls[Ub] = self.spec_bucket_calls.get(Ub, 0) + 1
        st["ret"] = time.perf_counter()
        st["post"] += st["ret"] - t1
        ids_out = out.reshape(W, n)
        if lazy_kk is not None:
            LZ.attach_verified(ids_out, LZ.verified_block(X, rows, W, n))
            self.spec_stats["lazy_rounds"] = self.spec_stats.get("lazy_rounds", 0) + 1
        if so_prov is not None:
            ids_out = SO.attach_caps(ids_out, so_prov.caps)
        return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids_out)

    def _verify_block(self, tokens, start_pos, num_valid_drafts, sampling_params, lz_users, lazy_kk):
        """DSV41_HOSTLOOP_PREFEED: the block ``_spec_verify`` builds for ``lazy_kk`` (its pre, VPRE form), without its side effects and with the
        draft columns as the plugin sent them (the drafts come later: from the device for the ctrl, from the read-back for the host copy).
        -> dict, or None where the stock path must run (a row the verify rejects, a row that needs seeding, a bucket reroute, no lazy k).
        """
        W, n = int(tokens.shape[0]), int(tokens.shape[1])
        K = self.spec.k
        if n != K + 1 or not lz_users or lazy_kk is None:
            return None
        nv_l = num_valid_drafts.reshape(-1).tolist()
        sp_l = start_pos.reshape(W, -1)[:, 0].tolist()
        kk_, ph_ = int(lazy_kk), self.slots.phys
        nv_l = [(min(int(x), kk_) if int(x) > 0 else 0) if ph_[i] in lz_users else x for i, x in enumerate(nv_l)]
        base_runner = self.spec
        kv = K
        if self.spec_adapt is not None:
            kv, base_runner = self.spec.runner_for(max([nv for nv, pos in zip(nv_l, sp_l) if pos >= 0] or [0]))
            n = kv + 1
            tokens = tokens[:, :n]
        runner, Ub = base_runner, self.U
        if self.spec_buckets:
            need = VS.pick_bucket(self.slots.users_needed(self.U), sorted(self.spec_buckets) + [self.U])
            if need < self.U:
                runner, Ub = self.spec_buckets[need], need
        elif self.spec_bucket_sets:
            need = self._load_bucket()
            if need is not None:
                from ..upstream.flash.tt.spec_adapt import bucket_route

                rs_ = self.spec_bucket_sets[need]
                kb = bucket_route(rs_, kv)
                if kb is None:
                    return None
                if kb != kv:
                    kv = kb
                    n = kv + 1
                    tokens = (
                        tokens[:, :n]
                        if tokens.shape[1] >= n
                        else torch.nn.functional.pad(tokens, (0, n - tokens.shape[1]))
                    )
                runner, Ub = rs_[kv], need
        B = VS.MESH_ROWS * Ub if runner is not base_runner else self.B
        row_of = None if runner is base_runner else {int(q): r for r, q in enumerate(runner.phys.tolist())}
        X = torch.zeros(B, n, dtype=torch.long)
        base = torch.zeros(B, dtype=torch.long)
        force = torch.zeros(B)
        rows = []
        live = self.slots.live
        for i in range(W):
            pos = sp_l[i]
            if pos < 0:
                continue
            p = ph_[i]
            if p not in live:
                return None
            nv = int(nv_l[i])
            if self.spec_adapt is None:
                if nv not in (0, K):
                    return None
            elif nv > kv:
                return None
            rows.append((i, p, pos, p if row_of is None else row_of[p], nv))
        if rows:
            rt_ = torch.tensor([(x[0], x[3], x[2], x[4]) for x in rows], dtype=torch.long)
            X[rt_[:, 1]] = tokens[rt_[:, 0]].long().clamp(min=0)
            base[rt_[:, 1]] = rt_[:, 2]
            force[rt_[:, 1]] = torch.where(rt_[:, 3] > 0, -1.0, 0.0)
        self._park_idle(base, (r[3] for r in rows), row_of)
        trimmed = [(x[1], x[4]) for x in rows if 0 < x[4] < kv]
        rows4 = [x[:4] for x in rows]
        ok_l, has_l = self.spec_ok.tolist(), self.spec_has.tolist()
        if any(ok_l[p] and not has_l[p] for _i, p, _pos, _r in rows4):
            return None  # (seeding before the round: device work of its own)
        cfg, hot_n = self._sampling_rows(sampling_params, rows4, runner, W, B)
        if hot_n and cfg is None:
            return None
        return dict(
            W=W, n=n, kv=kv, B=B, Ub=Ub, runner=runner, base_runner=base_runner, row_of=row_of, X=X, base=base, force=force,
            rows=rows4, nv_l=nv_l, trimmed=trimmed, cfg=cfg, hot=hot_n, tokens_n=tokens, lz_users=lz_users, lazy_kk=lazy_kk,
        )  # fmt: skip

    def _pf_go(self):
        """DSV41_HOSTLOOP_PREFEED_ADAPT (default 1; 0 = feed every round): feed only while the host still waits for the drafter. The feed
        moves host work in front of the wait; once the host reaches the drafter's event after it ended (wait EMA below the margin
        DSV41_HOSTLOOP_PREFEED_MARGIN ms, default 0.15) that work lands on the device's idle time instead, so the rounds go back to the stock
        path until the wait could hold the feed again (wait EMA > feed cost EMA + margin). Chooses a path only: same values either way.
        """
        if os.environ.get("DSV41_HOSTLOOP_PREFEED_ADAPT", "1") != "1":
            return True
        m = float(os.environ.get("DSV41_HOSTLOOP_PREFEED_MARGIN", "0.15"))
        w = getattr(self, "_pf_wait_ema", None)
        if w is None:
            return True
        on = getattr(self, "_pf_on", True)
        on = w > m if on else w > (getattr(self, "_pf_cost_ema", None) or 0.7) + m
        self._pf_on = on
        if not on:
            self.spec_stats["prefeed_skipped"] = self.spec_stats.get("prefeed_skipped", 0) + 1
        return on

    def _klag_choose(self):
        """DSV41_HOSTLOOP_KLAG: the lazy offer's k chosen before the drafter's read-back, from the confidences already read (one round
        older than ``_resolve_tail``'s choice; same rule, same round-time table). Clears the offer so ``_resolve_tail`` keeps this k.
        """
        lo, self._lazy_offer = self._lazy_offer, None
        op = torch.tensor(lo)
        K = self.spec.k
        kk = self.spec.choose(
            self.spec_conf[op],
            torch.ones(len(lo), dtype=torch.bool),
            max_pos=int(self.book.n[op].max()) + K + 1,
            bucket=self._load_bucket(),
        )
        self.choose_hist[kk] = self.choose_hist.get(kk, 0) + 1
        self._lazy_kk = kk
        self.spec_stats["klag"] = self.spec_stats.get("klag", 0) + 1
        return kk

    def _prefeed_plan(self, tokens, start_pos, kwargs, ks=None):
        """DSV41_HOSTLOOP_PREFEED, before the drafter's event: the block of every k the lazy offer can choose, each runner's ctrl uploaded
        with the plugin's tokens and the drafts copied on the device from the pack the drafter writes (hostloop.prefeed_copy). -> {k: block}
        (the one ``_resolve_tail`` chooses is used by ``_spec_verify``), or None (stock path)."""
        pend = getattr(self, "_tail_pending", None)
        lo = getattr(self, "_lazy_offer", None)
        if (
            pend is None
            or (lo is None and ks is None)
            or kwargs.get("grammar_bitmask") is not None
            or self.spec_adapt is None
        ):
            return None
        src = pend["runner"]
        pack = getattr(src, "_tail_pack", None)
        if pack is None or pend["pp"] is None:
            return None
        lz = set(getattr(self, "_lazy_users", set()))
        src_row = dict(zip(pend["pp"].tolist(), pend["rr"].tolist()))
        plan, done = {}, {}
        for k in ks or self.spec.ks:
            blk = self._verify_block(
                tokens, start_pos, kwargs.get("num_valid_drafts"), kwargs.get("sampling_params"), lz, k
            )
            if blk is None:
                return None
            r = blk["runner"]
            if not getattr(r, "pf_ready", lambda: False)() or not HLP.prefeed_ok(
                r.dec.ctrl, pack, r.pf_params, r.U, blk["n"], src.U
            ):
                return None
            # (rows of every mesh row: source = the user's row in the drafter's runner, copy = its valid drafts when it is a lazy row)
            U_src, U_dst, n = src.U, r.U, blk["n"]
            params = torch.zeros(r.rows * U_dst, 2, dtype=torch.int32)
            for _i, p, _pos, rr in blk["rows"]:
                m = min(int(blk["nv_l"][_i]), n - 1) if p in lz else 0
                if m <= 0:
                    continue
                s = src_row.get(p)
                if s is None or s // U_src != rr // U_dst:
                    return None
                params[rr] = torch.tensor([s % U_src, m], dtype=torch.int32)
            key = id(r)
            if key in done:  # (two k's on one runner: a bucket that holds one k only)
                if not (torch.equal(done[key][0], blk["X"]) and torch.equal(done[key][1], blk["base"])):
                    return None
                plan[k] = blk
                continue
            done[key] = (blk["X"], blk["base"])
            plan[k] = (blk, r, params, pack, U_src)
        for k, v in list(plan.items()):
            if isinstance(v, tuple):
                blk, r, params, pack_, U_src = v
                r.pf_upload(blk["X"], blk["base"], params, pack_, U_src, src_runner=src)
                plan[k] = blk
        for blk in plan.values():
            blk["tokens"], blk["start_pos"] = tokens, start_pos
        return plan

    def _specso_plan(self, prov, runner, rows, X, nv_l, B, n):
        """DSV41_SPECSO: (deferred mask or None, caps before the round) of a verify whose plugin sent a mask provider. Masked round iff a live structured row
        is restricted now (the M1 / M2 rule); unrestricted rows only get caps."""
        if not getattr(runner, "mask_on", False):
            raise ValueError(
                "a grammar mask provider on a verify call, but DSV41_STRUCTURED_SPEC is off / the runner has no mask buffer"
            )
        drafts = SO.drafts_by_row(X, rows, nv_l, n)
        pre = prov.free_caps(drafts)
        gpk = None
        if prov.active_rows([x[0] for x in rows]):
            self.spec_stats["masked_rounds"] = self.spec_stats.get("masked_rounds", 0) + 1
            gpk = SO.mask_thunk(prov, drafts, rows, B, n, runner, self.spec_stats)
        return gpk, pre

    def _resolve_tail(self):
        """DSV41_SPLIT_TAIL=1: collect the drafts / confidences of the last verify round (trace B2, the drafter, ran while the host did its post-processing) and book the round time. Called at the top of
        every entry that reads or rewrites the drafter bookkeeping or enqueues device work of its own (propose, verify, seeding, prefill, release, plain decode).
        """
        pend = getattr(self, "_tail_pending", None)
        if pend is None:
            return
        self._tail_pending = None
        r = pend["runner"]
        tr0 = time.perf_counter()
        d = r.finish_tail()
        tr1 = time.perf_counter()
        waited = (
            tr1 - tr0 > 3e-4
        )  # (the host had to wait: the device finished at ~tr1, so tr1 - t1 is the drafter's duration)
        if pend["pp"] is not None:
            pp, rr = pend["pp"], pend["rr"]
            self.spec_drafts[pp] = d[rr, : self.spec.k].to(torch.int32)
            if self.spec_adapt is not None and r.conf is not None:
                self.spec_conf[pp] = r.conf[rr].float()
        if self.spec_adapt is not None:
            # the adaptive-k table holds FULL round times (verify + accept + draft, like the single trace): the drafter's share is measured when the host waited for it, else the last measured value
            dm = getattr(self, "_drafter_ms", None)
            if waited:
                x = 1e3 * (tr1 - pend["t1"])
                dm = x if dm is None else 0.8 * dm + 0.2 * x
                self._drafter_ms = dm
            ms = pend["ms"] + (dm if dm is not None else 0.0)
            self.spec.note_round(pend["kv"], ms, bucket=pend["bucket"])
        lo = getattr(self, "_lazy_offer", None)
        if lo is not None:
            # the k of the round that verifies these drafts, chosen now that their confidences are in (propose_draft_tokens did not know them)
            self._lazy_offer = None
            op = torch.tensor(lo)
            K = self.spec.k
            kk = K
            if self.spec_adapt is not None:
                kk = self.spec.choose(
                    self.spec_conf[op],
                    torch.ones(len(lo), dtype=torch.bool),
                    max_pos=int(self.book.n[op].max()) + K + 1,
                    bucket=self._load_bucket(),
                )
                self.choose_hist[kk] = self.choose_hist.get(kk, 0) + 1
            self._lazy_kk = kk
        self.spec_stats["tail_resolved"] = self.spec_stats.get("tail_resolved", 0) + 1
        x_ = 1e3 * (tr1 - tr0) if waited else 0.0  # (the drafter wait: what a prefeed can hide its work in)
        self._pf_wait_ema = x_ if getattr(self, "_pf_wait_ema", None) is None else 0.8 * self._pf_wait_ema + 0.2 * x_
        if waited:
            self.spec_stats["tail_waited_ms"] = self.spec_stats.get("tail_waited_ms", 0.0) + 1e3 * (tr1 - tr0)
        if HTL.ON:
            HTL.mark("rt")

    def _sstat_dict(self):
        """Per-round timing accumulators of the spec stats line (cumulative between two log lines): round, gap between rounds, adapter pre / post / propose time, and the plugin's share of the gap split at
        the propose call (verify return -> propose start, propose end -> next verify start)."""
        return self.__dict__.setdefault(
            "_sstat",
            {
                "n": 0,
                "t": 0.0,
                "g": 0.0,
                "last": None,
                "pre": 0.0,
                "post": 0.0,
                "prop": 0.0,
                "rp": 0.0,
                "pv": 0.0,
                "ret": None,
                "p1": None,
            },
        )

    def _seed_items(self, extra):
        """Rows of a drafter seeding round: EVERY live user with a history (the replay writes the verify block of all rows: a user left out would get a dummy block at position 0). ``extra``
        {user: next token} of the rows that need seeding; every other live row continues from its last committed token (``spec_last``).
        """
        items = []
        for p in sorted(self.slots.live):
            n = int(self.book.n[p])
            if n == 0:
                continue
            if p in extra:
                first = int(extra[p])
            elif int(self.spec_last[p]) >= 0:
                first = int(self.spec_last[p])
            else:
                continue
            items.append((p, n, first))
        return items

    def _prefetch_next_feed(self, offer, ids, kk, lastd):
        """DSV41_HOSTOPT_PREFETCH=1: the block the plugin will build for the next verify is [committed token, offered drafts] of every offered row at position ``book.n`` (everything else idle). Hand it
        to the helper thread, which computes the host half of that round's feed while the engine schedules; ``SpecRunner._feed`` takes it only if the real block is identical (else computes as before).
        """
        if self.m.ac4k_verify is not None:
            return
        try:
            if not (hostopt.on("ENGRAM") and hostopt.on("PACK")) or self.spec is None:
                return
            if self.spec_buckets or (self.spec_bucket_sets and self._load_bucket() is not None):
                hostopt.PF.st["skipped"] += 1  # (a load-trace bucket runner serves the round: not predicted)
                return
            if self.spec_adapt is not None:
                kv, runner = self.spec.runner_for(kk)
            else:
                kv, runner = self.spec.k, self.spec
            if (
                getattr(runner.dec, "dev_rows", None) is not None
                or runner.phys is not None
                or runner.m.host_rows is None
            ):
                return
            n, B = kv + 1, runner.B
            if n != runner.n or ids.shape[1] < kv:
                return
            X = torch.zeros(B, n, dtype=torch.long)
            base = torch.zeros(B, dtype=torch.long)
            last, nn = lastd, self.book.n
            for i, p in offer:
                X[p, 0] = int(last[i])
                X[p, 1:] = ids[i, :kv].long()
                base[p] = int(nn[p])
            self._park_idle(base, (p for _, p in offer))
            hostopt.PF.submit(runner, X, base)
        except Exception as e:  # noqa: BLE001  (an optimisation hint must never fail the step)
            hostopt.PF.st["err"] += 1
            logger.warning(f"DSV4.1 prefetch hint failed: {e!r}")

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        """Hand out the drafts of the last round / seeding. A row is offered drafts only if it is inside the speculative range (ISL <= DSV41_VLLM_SPEC_ISL_MAX) and the token its drafts continue is the
        token the plugin committed. A row whose drafter state is not current (its prefill just finished, a draftless ordinary decode step, a mismatch) is SEEDED here (from its prefill's taps, else a replay of its last 128 tokens through
        the captured verify trace), so its first decode step is a real verify, not a forced single-token round."""
        from vllm_tt_plugin.spec_decode import DraftOutput

        # DSV41_LAZY_DRAFT=1: while the drafter of the last verify (trace B2) still runs, the offer is decided from what the host already has (committed token == the drafter's seed token) and answered with
        # placeholder drafts; the real drafts are read back at the next verify (or at any other entry that needs them). A proposal that needs seeding replays through the device: not lazy.
        lazy_ok = bool(self.lazy_draft and getattr(self, "_tail_pending", None) is not None)
        if not lazy_ok:
            self._resolve_tail()
            self._flush_keys("draft seeding")  # (a replay seeding reads the decode key slab)
        t_prop = time.perf_counter()
        K = self.spec.k
        W = int(committed_tokens.shape[0])
        ids = torch.zeros(W, int(num_drafts), dtype=torch.int32)
        nv = torch.zeros(W, dtype=torch.int32)
        offer, need, lastd = [], {}, {}
        cpos, ctok, cnt = committed_positions[:, 0].tolist(), committed_tokens.tolist(), accepted_counts.tolist()
        ok_l, has_l, last_l, n_l = (
            self.spec_ok.tolist(),
            self.spec_has.tolist(),
            self.spec_last.tolist(),
            self.book.n.tolist(),
        )
        for i in range(W):
            if cpos[i] < 0:
                continue
            p = self.slots.phys[i]
            if p not in self.slots.live:
                continue
            last = int(ctok[i][int(cnt[i]) - 1])
            lastd[i] = last
            if last < 0:
                continue
            if not ok_l[p]:
                self.spec_last[p] = last  # (kept for a later reseed of the other rows)
                continue
            if has_l[p] and last == int(last_l[p]):
                offer.append((i, p))
                continue
            if has_l[p]:
                logger.warning(
                    f"DSV4.1 spec: row {i} (user {p}) committed token {last} != the drafter's {int(last_l[p])}: reseeding"
                )
            if int(n_l[p]) > 0:
                need[p] = last
                offer.append((i, p))
        if need and lazy_ok:
            lazy_ok = False
            self._resolve_tail()
            self._flush_keys("draft seeding")
        if lazy_ok and offer:
            ids, nv = LZ.placeholder_offer(W, num_drafts, offer, K)
            self._lazy_users = getattr(self, "_lazy_users", set()) | {x[1] for x in offer}
            self._lazy_offer = sorted(self._lazy_users)
            self.spec_stats["lazy_proposals"] = self.spec_stats.get("lazy_proposals", 0) + 1
            st = self._sstat_dict()
            if st["ret"] is not None and t_prop - st["ret"] < 2.0:
                st["rp"] += t_prop - st["ret"]
            st["p1"] = time.perf_counter()
            st["prop"] += st["p1"] - t_prop
            return DraftOutput(draft_token_ids=ids, num_valid=nv)
        if lazy_ok:  # (nothing offered: nothing to be lazy about; the drafts of this round are still collected)
            self._resolve_tail()
        if need:
            self._spec_seed_active(self._seed_items(need), need)
            offer = [
                x for x in offer if bool(self.spec_ok[x[1]])
            ]  # (rows that could not be seeded safely now decode plain)
        if offer:
            oi, op = torch.tensor([x[0] for x in offer]), torch.tensor([x[1] for x in offer])
            ids[oi, :K] = self.spec_drafts[op]
            kk = K
            if self.spec_adapt is not None:
                # adaptive verification length: ONE k for the whole next round (the device block has one width), from the confidence of the drafts of the offered rows and the profiled round times
                pos_hi = int(self.book.n[op].max()) + K + 1
                kk = self.spec.choose(
                    self.spec_conf[op],
                    torch.ones(len(offer), dtype=torch.bool),
                    max_pos=pos_hi,
                    bucket=self._load_bucket(),
                )
                self.choose_hist[kk] = self.choose_hist.get(kk, 0) + 1
            nv[oi] = min(kk, int(num_drafts))
        if offer and hostopt.on("PREFETCH"):
            self._prefetch_next_feed(offer, ids, kk, lastd)
        st = self._sstat_dict()
        if st["ret"] is not None and t_prop - st["ret"] < 2.0:
            st["rp"] += t_prop - st["ret"]
        st["p1"] = time.perf_counter()
        st["prop"] += st["p1"] - t_prop
        return DraftOutput(draft_token_ids=ids, num_valid=nv)
