# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Interleaved and whole-prompt prefill for the ordinary paged decoder."""

import os
import time

import torch
from loguru import logger

from .capabilities import literal_images
from ..upstream.flash.tt import image_keys as IK
from ..upstream.flash.tt import vllm_state as VS
from ..upstream.flash.tt.prefill_waves import (
    cont_first_on,
    protect_partial_on,
    resume_record_on,
    sliver_extend_on,
)

_PAD_TOKEN = 0


class ChunkedPrefill:
    """Placement and continuation when the service uses the paged decoder for prefill."""

    def _chunk(self, max_len):
        return self.generator.prefill_chunk or self.generator.auto_chunk(max_len)

    def _resume_from_record(self, i, rid, row_tokens, total, st, p_old, mm=None, avoid=()):
        """DSV41_RESUME_FROM_RECORD: the carried prefill state of the continuation of request ``rid`` at ``st`` is gone (its slot was taken, a trace was re-captured). Instead of recomputing from position 0
        the block index is asked for the deepest record of the request's OWN prefix at or below ``st`` (its committed blocks + the halo record at that boundary are still resident unless evicted): the old
        user is given back and the request is planned / bound like a prefix hit (reservation -> ``prepare_hits`` -> restore). -> (user, hit tokens) or None (no record: recompute from 0).
        """
        paged = self.paged
        if paged is None or rid is None or total is None or st <= 0:
            return None
        if mm is not None and self._mm_row(mm, i)[0] is not None:  # (images: the key tokens would need the vision book)
            return None
        if p_old is not None:  # (its state is gone anyway: pages, index binding, tracker)
            if hasattr(self.m, "release_user"):
                self.m.release_user(p_old)
            self.inprog.drop(p_old)
            self.pf_done.discard(p_old)
            self.slots.live.discard(p_old)
        try:
            plan = paged.idx.plan_hit(rid, row_tokens, int(total), max_hit=int(st))
        except Exception:  # noqa: BLE001 - never worse than the recompute
            logger.exception("DSV4.1 resume from record: plan_hit failed")
            plan = None
        if p_old is not None:
            self.slots.live.add(p_old)  # (restored below unless the plan took another user)
        if plan is None or plan.hit_tokens <= 0 or plan.user < 0:
            self.protect_stats["record_misses"] += 1
            return None
        if plan.user in avoid or (plan.user in self.slots.live and plan.user != p_old):
            paged.idx.cancel(rid)
            self.protect_stats["record_misses"] += 1
            return None
        if p_old is not None and plan.user != p_old:
            self.slots.live.discard(p_old)
        self.protect_stats["record_resumes"] += 1
        self.protect_stats["record_resume_tokens"] += int(plan.hit_tokens)
        logger.info(
            f"DSV4.1 resume from record: request {rid} lost its carried state at {st}: resumes at {plan.hit_tokens} (record) on user {plan.user} instead of 0 ({st - plan.hit_tokens} tokens recomputed)"
        )
        return plan.user, int(plan.hit_tokens)

    def _lag_start(self, p, st, e=None):
        """start of the continuation piece of user ``p`` that vLLM reports at ``st``: ``st`` when the carried state is at ``st``, the model's carried end when the previous piece was cut back
        (piece lag: tokens [end, st) are computed now), else None (the carried state is gone: recompute from position 0).
        """
        r = self.m.__dict__.get("pf_resume", {}).get(p)
        if r == st:
            return st
        if self.piece_lag and p in self.inprog.users:
            end = self.inprog.users[p][0]
            if r == end < st == self.inprog.reported.get(p, end):
                return end
            if (
                getattr(self, "protect", False) or getattr(self, "sliver", False)
            ) and r == end > st == self.inprog.reported.get(p, end):
                self.protect_stats["ahead_resumes"] += 1
                return end  # (the model is one chunk ahead of vLLM's piece start: a prefix hit extended to a chunk; the piece may end before ``end``: skipped by the caller)
        return None

    def _busy_rows(self):
        """Mesh rows that hold the carried state of a prompt in progress (one prefill slot per row: another prompt prefilled in such a row evicts it). A user counts while its
        carried state is intact (the model's ``pf_resume`` equals its recorded end) and its last piece did not end its prompt.
        """
        U = self.U
        resume = self.m.__dict__.get("pf_resume", {})
        return {
            p // U for p, (end, _) in tuple(self.inprog.users.items()) if p not in self.pf_done and resume.get(p) == end
        }

    def _place_row_aware(self, toks, starts, ends, empty_slots, request_ids=None, avoid=(), totals=None, mm=None):
        """Users of the rows of one prefill call (DSV41_PREFILL_ROW_AWARE=1, few prefill slots per mesh row): first every continuation finds its carried user and is bound to the state slot the
        plugin gave it (the plugin shifts the slots of the continuing prompts when a request leaves the prefill batch, so the logical slot of a NEW prompt can still map to the user of a
        continuation that comes later in the call); then each new prompt takes a free user of a mesh row without an in-progress prompt (fewest live users first, so that the decoders spread
        over the rows too). A row with an in-progress prompt is the last resort (evicts it: counted in ``row_stats``). -> (items, phys) in call order.
        """
        N, U = len(ends), self.U
        eff, chosen = list(starts), [None] * N
        self.hit_rows_last = hit_rows = set()
        for i in range(N):
            st = starts[i]
            if st <= 0:
                continue
            rid_i = request_ids[i] if request_ids is not None and i < len(request_ids) else None
            if self.paged is not None and rid_i is not None:
                # a prefix hit of the paged cache (start > 0 of a NEW request): the scheduler reserved a free user on the row that holds the blocks; the request runs on THAT user and keeps its start
                # (the model restores the cached state and computes only [start, end)). Without this the start was reset to 0 below: a full recompute per hit.
                plan = self.paged.idx.reservation(rid_i)
                if (
                    plan is not None
                    and plan.hit_tokens == st
                    and plan.user not in self.slots.live
                    and plan.user not in chosen
                ):
                    chosen[i] = plan.user
                    self.slots.bind(empty_slots[i], plan.user)
                    self.slots.live.add(plan.user)
                    hit_rows.add(i)
                    continue
            p = self.inprog.find(
                st,
                toks[i, :st],
                exclude=[c for c in chosen if c is not None],
                lag=self.piece_lag,
                ahead=(getattr(self, "protect", False) or getattr(self, "sliver", False)),
            )
            r_ = None if p is None else self._lag_start(p, st)
            if p is not None:
                self.slots.bind(
                    empty_slots[i], p
                )  # (also when its carried state is gone: it recomputes in its own user, no second user is claimed)
                self.slots.live.add(p)
                chosen[i] = p
            if r_ is not None:
                eff[i] = r_
            else:
                rr = None
                if getattr(self, "resume_record", False):
                    rr = self._resume_from_record(
                        i,
                        rid_i,
                        toks[i],
                        None if totals is None or i >= len(totals) else totals[i],
                        st,
                        p,
                        mm,
                        avoid=list(avoid) + [c for c in chosen if c is not None and c != p],
                    )
                if rr is not None:
                    chosen[i] = rr[0]
                    self.slots.bind(empty_slots[i], rr[0])
                    self.slots.live.add(rr[0])
                    eff[i] = rr[1]
                    hit_rows.add(i)
                    continue
                (logger.info if getattr(self.m, "apc", None) is not None else logger.warning)(
                    f"DSV4.1 chunk continuation at {st} without carried state: recomputing from position 0"
                )
                eff[i] = 0
        busy = self._busy_rows() | {p // U for p in chosen if p is not None}
        for i in range(N):
            if chosen[i] is not None:
                continue
            p, clean = self.slots.claim_rowaware(
                empty_slots[i],
                busy,
                U,
                avoid,
                full_rows=(
                    self._full_rows([c for c in chosen if c is not None]) if getattr(self, "protect", False) else ()
                ),
            )
            self.row_stats["placed"] += 1
            if not clean:
                self.row_stats["conflicts"] += 1
                logger.warning(
                    f"DSV4.1 prefill placement: no mesh row without an in-progress prompt for the new prompt of slot {empty_slots[i]}: user {p} (row {p // U}) evicts the prompt there"
                )
            busy.add(p // U)
            chosen[i] = p
            self.pf_done.discard(p)
        items = [(chosen[i], toks[i], eff[i], ends[i]) for i in range(N)]
        return items, list(chosen)

    def _interleave_chunk(self):
        c = (
            int(os.environ.get("DSV41_VLLM_CHUNK", "0")) or self.generator.prefill_chunk or 512
        )  # (initialize_vllm_model rounds the model context up to it)
        if c % 128:
            raise ValueError(f"prefill chunk {c} must be a multiple of 128")
        return c

    def _prefill_interleaved(
        self,
        tokens,
        ends,
        empty_slots,
        start_pos,
        device_sampling,
        enable_trace,
        sampling_params=None,
        mm=None,
        prefill_final=None,
        prefill_total=None,
        request_ids=None,
    ):
        """Prefill of the new requests / prompt chunks while other requests keep decoding (``Model.prefill_interleaved``): tokens [N, >= max end] (every prompt from
        position 0), ``ends`` the end position of this chunk of every row (= the prompt length for a whole prompt), ``start_pos`` the start (0 for a new request).
        A row with start > 0 is a continuation chunk of a request that is prefilled over several steps; the first token returned for a chunk that is not the last one
        of its prompt is meaningless (the plugin discards it). Positions [start, end) are computed in windows of one chunk (a model-wide constant).
        """
        N = len(ends)
        self.protect = protect_partial_on()
        self.resume_record = resume_record_on()
        self.sliver = sliver_extend_on()
        _pf = os.environ.get(
            "DSV41_PIECE_LAG_FILE"
        )  # live switch (A/B in one boot): the file holds 0 or 1; absent file = the env default
        if _pf and os.path.exists(_pf):
            try:
                self.piece_lag = open(_pf).read().strip() == "1"
            except OSError:
                pass
        starts = (
            [int(x) for x in (start_pos.tolist() if hasattr(start_pos, "tolist") else start_pos)]
            if start_pos is not None
            else [0] * N
        )
        toks = tokens.reshape(N, -1)
        if empty_slots is None:
            used = {self.slots.phys[s] for s in range(self.max_num_seqs) if self.slots.phys[s] in self.slots.live}
            free = [s for s in range(self.max_num_seqs) if self.slots.phys[s] not in used]
            if len(free) < N:
                raise RuntimeError(f"{N} prefills but only {len(free)} free slots")
            empty_slots = free[:N]
        empty_slots = [int(s) for s in empty_slots]
        t0 = time.perf_counter()
        items, phys = [], []
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        balanced = bool(U and Up and Up < U)  # few prefill slots per mesh row: spread concurrent prompts over the rows
        load = {}
        for p_ in self.inprog.users:
            load[p_ // U if U else 0] = load.get(p_ // U if U else 0, 0) + 1
        rowaware = self.row_aware and balanced
        hit_rows = set()  # rows that start on a user reserved for a prefix hit of the paged cache (NEW requests that begin at start > 0)
        avoid = (
            self.paged.idx.reserved_all() if self.paged is not None else ()
        )  # users reserved for hits of OTHER requests: a new prompt must not claim them
        if rowaware:
            for i in range(N):
                if not 0 <= starts[i] < ends[i]:
                    raise ValueError(f"chunk [{starts[i]}, {ends[i]}) of row {i} is empty or reversed")
            items, phys = self._place_row_aware(
                toks,
                starts,
                ends,
                empty_slots,
                request_ids,
                avoid,
                totals=prefill_total if prefill_total is not None and len(prefill_total) == N else None,
                mm=mm,
            )
            hit_rows |= self.hit_rows_last
        # DSV41_CONT_FIRST=1 (default off): continuations are bound before NEW prompts claim a user (the row-aware placement does this already). Without it a new prompt that comes first in the call
        # claims the user its logical slot maps to, which is the carried user of a continuation later in the call (the plugin shifts the state slots when the first finisher starts decoding):
        # that continuation then finds its user taken and recomputes from position 0, and so does every continuation after it (T25: Up = U = 4, 34-43 % of a c16 wave).
        cont_first = cont_first_on()
        order = sorted(range(N), key=lambda i: starts[i] <= 0) if cont_first and not rowaware else range(N)
        by_i = {}
        for i in order:
            if rowaware:
                break
            st, e, slot = starts[i], ends[i], empty_slots[i]
            if not 0 <= st < e:
                raise ValueError(f"chunk [{st}, {e}) of row {i} is empty or reversed")
            p = None
            rid_i = request_ids[i] if request_ids is not None and i < len(request_ids) else None
            if st > 0 and self.paged is not None and rid_i is not None:
                # a prefix hit of the paged cache: the scheduler reserved a free user on the row that holds the blocks; this request must run on THAT user
                plan = self.paged.idx.reservation(rid_i)
                if (
                    plan is not None
                    and plan.hit_tokens == st
                    and plan.user not in self.slots.live
                    and plan.user not in phys
                ):
                    p = plan.user
                    self.slots.bind(slot, p)
                    self.slots.live.add(p)
                    hit_rows.add(i)
            if st > 0 and p is None:
                p = self.inprog.find(
                    st,
                    toks[i, :st],
                    exclude=phys,
                    lag=self.piece_lag,
                    ahead=(getattr(self, "protect", False) or getattr(self, "sliver", False)),
                )  # (prompts with the same prefix have the same carried state: each continuation takes a distinct one)
                r_ = None if p is None else self._lag_start(p, st)
                p_old = p
                if p is not None and r_ is None:
                    p = None  # its carried prefill state was lost (re-captured trace / unmasked trace): recompute from position 0
                rr = None
                if p is None and getattr(self, "resume_record", False):
                    rr = self._resume_from_record(
                        i,
                        rid_i,
                        toks[i],
                        int(prefill_total[i]) if prefill_total is not None and len(prefill_total) == N else None,
                        st,
                        p_old,
                        mm,
                        avoid=list(avoid) + list(phys),
                    )
                if rr is not None:
                    p, st = rr
                    self.slots.bind(slot, p)
                    self.slots.live.add(p)
                    hit_rows.add(i)
                elif p is not None:
                    st = r_  # (the previous piece was cut back: resume at the model's carried end)
                    self.slots.bind(slot, p)
                    self.slots.live.add(p)
                else:
                    if (
                        os.environ.get("DSV41_STATE_DEBUG", "0") == "1"
                    ):  # (T25: why is the carried state gone? who took the user / what does the tracker say)
                        taken_ = [(j, q) for j, q in enumerate(phys)]
                        logger.info(
                            f"DSV4.1 state debug: row {i} (slot {slot}, start {st}) lost: find -> user {p_old}, pf_resume {self.m.__dict__.get('pf_resume', {}).get(p_old)}, "
                            f"tracker {None if p_old is None else self.inprog.users.get(p_old, (None,))[0]}, reported {self.inprog.reported.get(p_old)}, "
                            f"users claimed so far in this call {taken_}, call starts {list(starts)}, slot map phys[slot]={self.slots.phys[slot]}, live={sorted(self.slots.live)}"
                        )
                    # (with prefix caching vLLM reports hits of its own block cache for NEW requests: the model's snapshot store decides what is reused, see Model.prefill_interleaved)
                    (logger.info if getattr(self.m, "apc", None) is not None else logger.warning)(
                        f"DSV4.1 chunk continuation at {st} without carried state: recomputing from position 0"
                    )
                    st = 0
            if p is None:
                if cont_first:  # (a user of this call is never claimed by a second prompt)
                    avoid = list(avoid) + [q for q in phys if q not in avoid]
                fr_ = self._full_rows(phys) if getattr(self, "protect", False) else ()
                if (self.bucketing or (hasattr(self.m, "slot_buckets_active") and self.m.slot_buckets_active())) and U:
                    p = self.slots.claim_packed(
                        slot, load, U, avoid, full_rows=fr_
                    )  # lowest in-row index: the live set stays inside the smallest decode bucket (and, DSV41_PREFILL_SLOT_BUCKETS, the prefilling users inside the smallest slot bucket)
                else:
                    p = (
                        self.slots.claim_balanced(slot, load, U, avoid, full_rows=fr_)
                        if balanced
                        else self.slots.claim([slot], avoid)[0]
                    )
            by_i[i] = (p, toks[i], st, e)
            phys.append(p)
        if by_i:
            items = [by_i[i] for i in range(N)]
            phys = [it[0] for it in items]
        if len(set(phys)) != N:
            raise ValueError(f"duplicate prefill slots {empty_slots}")
        # a piece must not END INSIDE an image span (the vision splice needs whole images): vLLM rolls a piece back before an image only while the image's encoder output is not cached, a repeat of an
        # image request gets pieces cut by the budget / first-step cap anywhere. Such a piece is shortened to the chunk boundary below the span (nothing to compute when that is not past its start); the
        # request's next piece then finds no carried state and recomputes from position 0 (vision_state.cut_end).
        ends = [int(e) for e in ends]
        rep_ends = list(ends)  # the ends vLLM reported (its next piece of a request starts there)
        skipped = set()
        if self.piece_lag and prefill_final is not None and len(prefill_final) == N:
            # a piece that does not end its prompt must end on a chunk boundary: the model resumes only from one (an unaligned end would make the next piece recompute from position 0). The rest
            # of the piece is computed with the next piece (the tracker keeps vLLM's end as ``reported``).
            C_ = self._interleave_chunk()
            for i, (p, t, st, e) in enumerate(items):
                a_ = e // C_ * C_
                if prefill_final[i]:
                    continue
                if (
                    (getattr(self, "protect", False) or getattr(self, "sliver", False)) and e <= st
                ):  # (the model is already ahead of this piece: the one-chunk extension of a prefix hit below)
                    skipped.add(i)
                    continue
                if a_ >= e:
                    continue
                tot_i = int(prefill_total[i]) if prefill_total is not None and len(prefill_total) == N else None
                if (
                    (getattr(self, "sliver", False) or (getattr(self, "protect", False) and i in hit_rows))
                    and a_ <= st
                    and st % C_ == 0
                    and tot_i is not None
                    and st + C_ < tot_i
                    and toks.shape[1] >= st + C_
                ):
                    # a prefix hit whose first piece is shorter than a chunk (the step budget ran out): skipping it would lose the hit (nothing registered, the next piece finds no carried state and recomputes
                    # the whole prompt from 0). The hit is restored and ONE chunk computed; the model then runs one chunk ahead of vLLM's piece start (``PrefillTracker.find(ahead)``).
                    items[i], ends[i] = (p, t, st, st + C_), st + C_
                    self.protect_stats["extended_hits"] += 1
                    logger.info(
                        f"DSV4.1 prefill (interleave): prefix hit piece [{st}, {e}) of user {p} is shorter than a chunk: restore + one chunk computed ([{st}, {st + C_})), vLLM continues at {e}"
                    )
                    continue
                if a_ <= st:
                    skipped.add(i)
                    logger.info(
                        f"DSV4.1 prefill (interleave): piece [{st}, {e}) of user {p} ends inside a chunk: nothing to compute before {a_}, continued with the next piece"
                    )
                else:
                    items[i], ends[i] = (p, t, st, a_), a_
        mm_sp = {}  # user -> the plugin's image placeholder spans [(offset, length, identifier)] of ALL images of the request (also the ones whose pixels vLLM stripped: inside its prefix hit)
        if literal_images():
            for i, (p, _, st, e) in enumerate(items):
                mm_sp[p] = self._mm_spans(mm, i)
                if getattr(self.m, "apc", None) is not None:
                    self.m.apc.set_mm(p, mm_sp[p])  # ([] = a text-only request, see PrefixCache.set_mm)
                if self.paged is not None:
                    self.m.apc_paged.set_info(
                        p,
                        mm_sp[p],
                        self._mm_salt(mm, i),
                        request_ids[i] if request_ids is not None and i < len(request_ids) else None,
                    )
        if self.vbook is not None:
            for i, (p, t, st, e) in enumerate(items):
                if i in skipped:
                    continue
                pv_, gr_ = self._mm_row(mm, i)
                if pv_ is None:
                    continue
                if mm_sp.get(p):  # spans from vLLM: no token search (a literal in the text is not an image)
                    cut = IK.cut_end_spans(mm_sp[p], e, align=self._interleave_chunk())
                else:
                    cut = self.vbook.cut_end(toks[i], e, gr_, align=self._interleave_chunk())
                if cut < e:
                    logger.warning(
                        f"DSV4.1 prefill (interleave): piece [{st}, {e}) of user {p} ends inside an image span: {'nothing to compute before the image' if cut <= st else f'shortened to [{st}, {cut})'}; {'the next piece resumes at the carried end (piece lag)' if self.piece_lag else 'the request recomputes from 0 at its next piece'}"
                    )
                    if cut <= st:
                        skipped.add(i)
                    else:
                        items[i], ends[i] = (p, t, st, cut), cut
        eff = [
            it[2] for it in items
        ]  # effective starts: a request whose reported start (a vLLM prefix hit) had no carried state is a NEW request (start 0)
        S = max(ends)
        chunk = self._interleave_chunk()
        self.s_pad_cur = max(self.s_pad_cur, VS.s_pad_bucket(S, chunk, self.s_pad_policy))
        samp = VS.row_sampling(sampling_params, N) if device_sampling else None
        sampled = [] if samp is None else [i for i in range(N) if not VS.row_is_greedy(samp[0][i], samp[1][i])]
        if samp is not None:
            for i, p in enumerate(phys):  # per-request seed: its own generator, advanced by every draw of this request
                if samp[3][i] is not None and (eff[i] == 0 or i in hit_rows):
                    self.gens[p] = torch.Generator().manual_seed(int(samp[3][i]))
                elif eff[i] == 0 or i in hit_rows:
                    self.gens.pop(p, None)
        want_logits = (not device_sampling) or bool(
            sampled
        )  # sampled rows: the first token is drawn on the host from the full logits row (one row per request)
        logger.info(
            f"DSV4.1 prefill (interleave): chunks {[(it[2], it[3]) for it in items]} in slots {empty_slots} (users {phys}), chunk {chunk}, "
            f"S_pad {self.s_pad_cur}, {'host sampling' if want_logits else 'device sampling'}"
        )
        if (
            os.environ.get("DSV41_STATE_DEBUG", "0") == "1"
        ):  # one line per call: what vLLM asked, what the tracker / model hold for every user of the call (T24, state-loss hunt)
            res_ = self.m.__dict__.get("pf_resume", {})
            logger.info(
                "DSV4.1 state debug call: "
                + "; ".join(
                    f"row {i} user {phys[i]} vllm [{starts[i]}, {rep_ends[i]}) planned [{items[i][2]}, {items[i][3]}){' SKIPPED' if i in skipped else ''}{' HIT' if i in hit_rows else ''}"
                    f" tracker {self.inprog.users.get(phys[i], (None,))[0]}/{self.inprog.reported.get(phys[i])} pf_resume {res_.get(phys[i])} reserved {self.paged.idx.reservation(request_ids[i]) is not None if self.paged is not None and request_ids is not None and i < len(request_ids) else None}"
                    for i in range(N)
                )
                + f" | bucket {getattr(self.m, 'slot_buckets_active', lambda: None)()} final {list(prefill_final) if prefill_final is not None else None} total {list(prefill_total) if prefill_total is not None else None}"
            )
        vis = None
        rows_mm = [self._mm_row(mm, i) for i in range(N)]
        if any(pv is not None for pv, _ in rows_mm) and self.vbook is None:
            raise ValueError("a request carries images but the server was started without image input (DSV41_VISION=1)")
        if self.vbook is not None and literal_images():
            for i in hit_rows:  # (a prefix hit starts the request at start > 0: the vision state of the user's previous request must not survive)
                if i < len(items) and items[i][2] > 0 and phys[i] not in self.inprog.users:
                    self.vbook.drop(phys[i])
        if self.vbook is not None:
            seqs = self.vbook.update_many(
                [
                    (p, toks[i], e, rows_mm[i][0], rows_mm[i][1], st, self._mm_salt(mm, i))
                    for i, (p, _, st, e) in enumerate(items)
                    if i not in skipped
                ],
                mm_spans=mm_sp or None,
            )  # the images of the whole call are encoded together (up to 4 at a time over the mesh rows)
            vis = {p: seq for p, seq in seqs.items() if seq is not None}
            if vis:
                logger.info(
                    f"DSV4.1 prefill (interleave): images in users {sorted(vis)} ({sum(len(v.spans) for v in vis.values())} spans)"
                )
        run = [it for i, it in enumerate(items) if i not in skipped]
        rid_map = None
        if self.paged is not None and request_ids is not None and len(request_ids) == N:
            rid_map = {phys[i]: request_ids[i] for i in range(N) if i not in skipped}
        final_map = None
        if (
            prefill_final is not None and len(prefill_final) == N
        ):  # (plugin capability prefill_lookahead: which rows end their sequence in this step)
            final_map = {phys[i]: bool(prefill_final[i]) for i in range(N) if i not in skipped}
        total_map = None
        if (
            prefill_total is not None and len(prefill_total) == N
        ):  # (plugin capability prefill_lookahead: the whole length of every request's sequence: bounded replay, DSV41_PF_REPLAY)
            total_map = {phys[i]: int(prefill_total[i]) for i in range(N) if i not in skipped}
        t_call0 = time.perf_counter()
        res = (
            self.m.prefill_interleaved(
                run,
                chunk,
                s_pad_max=self.s_pad_cur,
                want_logits=want_logits,
                vis=vis or None,
                **({} if final_map is None else {"final": final_map}),
                **({} if total_map is None else {"totals": total_map}),
                **({} if rid_map is None else {"rids": rid_map}),
            )
            if run
            else {}
        )
        t_call1 = time.perf_counter()
        for i in skipped:  # (the scheduler discards the token of a piece that does not finish its prompt)
            res[phys[i]] = (0, None)
            if self.piece_lag:
                self.inprog.bump(
                    phys[i], rep_ends[i]
                )  # (its next piece resumes at the carried end; vLLM reports rep_ends[i] as the start)
        for i, p in enumerate(phys):
            if i in skipped:
                continue
            self.book.set_prompt(p, toks[i, : ends[i]].reshape(-1))
            self.inprog.update(p, ends[i], toks[i], reported=rep_ends[i])
            if self.row_aware:
                self.final_seen = self.final_seen or final_map is not None
                if final_map is not None and final_map.get(p):
                    self.pf_done.add(p)
                else:
                    self.pf_done.discard(p)
            if self.spec is not None:
                self.spec_has[p] = (
                    False  # the drafter is seeded when the plugin asks for the first drafts of this request (propose_draft_tokens)
                )
                if eff[i] == 0 or i in hit_rows:
                    self.spec_ok[p] = True
                if ends[i] > self.spec_isl_max:
                    self.spec_ok[p] = False  # ISL beyond the speculative range: this request decodes plain
        self.timing["prefill"] = time.perf_counter() - t0
        self._calls["prefill"] += 1
        if isinstance(self.m.timing, dict):  # (call timeline: adapter work before / after the model call)
            self.m.timing["adapter_pre_s"] = round(t_call0 - t0, 4)
            self.m.timing["adapter_post_s"] = round(time.perf_counter() - t_call1, 4)
        logger.info(f"DSV4.1 prefill (interleave) done in {self.timing['prefill']:.2f} s (model: {self.m.timing})")
        if device_sampling:
            first = [int(res[p][0]) for p in phys]
            for i in sampled:
                lg = res[phys[i]][1]
                if lg is not None:
                    first[i] = VS.sample_from_logits(
                        lg.float(), samp[0][i], samp[1][i], samp[2][i], self._gen_for(phys[i])
                    )
            return torch.tensor(first, dtype=torch.int32).reshape(N)
        vocab = next((int(res[p][1].numel()) for p in phys if res[p][1] is not None), 0)
        return (
            torch.stack([res[p][1] if res[p][1] is not None else torch.zeros(vocab) for p in phys])
            .float()
            .reshape(N, 1, -1)
        )
