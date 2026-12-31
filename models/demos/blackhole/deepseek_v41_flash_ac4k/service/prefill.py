# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Translate vLLM slots, reservations and input pieces to the AC4K Prefill driver."""

import json
import os
import time

from ..prefill.driver import BOUND, PIECE_GRID, PREFILL, PCapacity, PItem, enabled, images_enabled, resume_fits
from ..upstream.flash.tt import admit_shadow as AS
from ..upstream.flash.tt import ph_flags as PF

REL7_PREFILL_INERT = (
    "DSV41_PIECE_LAG",
    "DSV41_SLIVER_EXTEND",
    "DSV41_PREFILL_ROW_AWARE",
    "DSV41_CONT_FIRST",
    "DSV41_RESUME_FROM_RECORD",
)


def build(gen):
    if not enabled():
        return None
    cap = PCapacity.from_env()
    pp = gen.m.compile_prefill(cap, restart=_restart_hook, retry=_retry_hook())
    for name in REL7_PREFILL_INERT:
        if os.environ.get(name, "0") == "1":
            gen_log(f"pone: {name}=1 is a rel7-prefill switch; P-only prefill ignores it")
    # DSV41_PROTECT_PARTIAL is NOT inert: the scheduler thread's free users of a row (``_free_users_of_row`` -> ``_protect_free``) keep at most Up users per row for new prompts / APC hit
    # reservations (rel7's prefill slots). P has no per-row prefill slot: off, also its live switch file.
    if os.environ.get("DSV41_PROTECT_PARTIAL", "0") == "1" or os.environ.get("DSV41_PROTECT_PARTIAL_FILE"):
        gen_log(
            "pone: DSV41_PROTECT_PARTIAL (rel7 prefill slots per row) forced off: it would cap APC hit reservations at Up users per row"
        )
    os.environ["DSV41_PROTECT_PARTIAL"] = "0"
    os.environ.pop("DSV41_PROTECT_PARTIAL_FILE", None)
    gen_log(
        f"pone ON: every prefill runs on P ({type(pp.backend).__name__}); step {cap.step_tokens} tokens, sizes {cap.sizes}, {cap.step_users} request(s) per step, {cap.inflight} chunk(s) in flight"
    )
    return pp


def idle_check_after_release(gen):
    """``DSV41_PONE_IDLE_CHECK=1`` (default off; the Phase B server smoke's abort / release check A1, state/pone_apc_to_sched.md): once a release leaves no
    request on P and no live model user, run the backend's ``idle_check()`` (ApcBackend: index invariants, no request / reservation, every block's refs 0,
    pages free per row) and log ``DSV4.1 pone idle check: ok=<bool> <why>``. Host only. -> ok, or None when not checked.
    """
    if os.environ.get("DSV41_PONE_IDLE_CHECK", "0") != "1" or gen.pp is None:
        return None
    if gen.pp.lc.lives or getattr(gen.slots, "live", None):
        return None
    chk = getattr(gen.pp.backend, "idle_check", None)
    if chk is None:
        return None
    ok, why = chk()
    gen_log(f"DSV4.1 pone idle check: ok={bool(ok)} {why}")
    return bool(ok)


def gen_log(msg):
    try:
        from loguru import logger

        logger.opt(depth=1).info(msg)  # (the caller's function in the line, as the rel7 adapter's lines)
    except ImportError:  # (CPU test hosts)
        print(msg)


def _resume_from_own_blocks(gen, i, rid, toks, total, st):
    """a piece at ``st`` > 0 of a request this driver does not hold and that has no reservation: a preempted request whose re-plan lost its reservation, or vLLM's own hit the model's
    index cannot honour. Ask the index for the deepest record of the request's own prefix at or below ``st`` (``_resume_from_record`` of the rel7 path, without the rel7 tracker). -> (user, hit)
    or None (start from 0)."""
    paged = getattr(gen, "paged", None)
    if paged is None or rid is None or total is None:
        return None
    # (the lookup does not know whether the request has images, and an image request runs at the main size: the main size's fit, which
    # implies the lane's)
    fits = lambda h, n, _img: resume_fits(h, n, image=True)  # noqa: E731
    try:
        plan = paged.idx.plan_hit(rid, toks, int(total), max_hit=int(st), fits=fits)
    except Exception:  # noqa: BLE001 - never worse than a recompute
        return None
    if plan is None or plan.hit_tokens <= 0 or plan.user < 0 or plan.user in gen.slots.live:
        if plan is not None and plan.hit_tokens > 0:
            paged.idx.cancel(rid)
        return None
    return plan.user, int(plan.hit_tokens)


def prebind_hook(gen, rid, user, hit, total):
    """pone wire hunk (pre-bind, sched's plugin 2957b0c: the runner's hand_prebinds, model thread, before the step's forward): pre-bind
    request ``rid`` at its APC hit. ``user`` -1: the user of rid's reservation (the plan_hit the scheduler just made; HitPlan.user, the
    global physical user). -> h or None (declined: no P driver, no reservation, a hit other than the reservation's, PPrefill.prebind's
    own declines)."""
    pp = getattr(gen, "pp", None)
    if pp is None:
        return None
    if pp.lc.user_of(rid) is not None:  # (a live request of P: rr's next pick, parked -> the switch pre-bind)
        return pp.preunpark(rid)
    u = int(user)
    if u < 0:
        a = getattr(getattr(pp, "backend", None), "apc", None)
        idx = getattr(a, "idx", None)
        plan = idx.reservation(rid) if idx is not None else None
        if plan is None or int(plan.user) < 0 or int(plan.hit_tokens) != int(hit):
            k = "prebind_declined_no_reservation"
            pp.stats[k] = pp.stats.get(k, 0) + 1
            return None
        u = int(plan.user)
    return pp.prebind(u, rid, int(hit), int(total), nocommit=False, tokens=None)


def prebind_cancel(gen, rid, why="cancel"):
    """pone wire hunk (pre-bind cancel, model thread): a pre-bound request that will not take its first piece as planned (aborted while
    waiting, its TTL expired, its hit changed at admission): P's binding goes (PPrefill.abort: the store's deferred plan dropped), the APC
    index binding goes (idx.release: pins, pages, user), the user's pages go (Model.release_user, as release_request). -> True when rid
    was pre-bound. The scheduler must not re-plan rid before this ran (one step later)."""
    pp = getattr(gen, "pp", None)
    u = pp.prebound_user(rid) if pp is not None else None
    if u is None:
        return False
    pp.abort(u)
    a = getattr(getattr(pp, "backend", None), "apc", None)
    if getattr(a, "idx", None) is not None:
        a.idx.release(rid)
    if hasattr(gen.m, "release_user"):
        gen.m.release_user(u)
    else:
        gen.m.pool.release(u)
    pp.stats["prebind_cancelled"] = pp.stats.get("prebind_cancelled", 0) + 1
    pp.log(f"pone: pre-bound request {rid} (user {u}) cancelled ({why}): P binding, APC binding and pages released")
    return True


def _retry_hook():
    """pone wire hunk (rr): the plugin's prefix_hooks.request_retry_later when it has one (sched's plugin), else None (PBusy stays loud)"""
    try:
        from vllm_tt_plugin.prefix_hooks import request_retry_later
    except ImportError:
        return None
    return request_retry_later


def _restart_hook(rid):
    """A-10: PPrefill's restart (an image request whose hit was lost at bind time) -> the plugin's ``request_restart_from_zero``; loud without it"""
    try:
        from vllm_tt_plugin.prefix_hooks import request_restart_from_zero
    except ImportError as e:
        raise ValueError(f"pone: image request {rid} needs a restart from 0 and the plugin has no restart hook") from e
    request_restart_from_zero(rid)


def _request_restarts(rejected, request_ids, phys):
    """the rows ``p_vision.prepare_step`` rejected -> the plugin restarts their requests from position 0 (``prefix_hooks.request_restart_from_zero``). A loud
    failure when the plugin has no such hook or the call carries no request ids (the row cannot be served correctly). -> the row indices.
    """
    rejected = set(rejected or ())
    if not rejected:
        return set()
    try:
        from vllm_tt_plugin.prefix_hooks import request_restart_from_zero
    except ImportError as e:
        raise ValueError(
            f"pone: image rows {sorted(rejected)} need a restart from 0 and the plugin has no restart hook"
        ) from e
    for i in sorted(rejected):
        rid = request_ids[i] if request_ids is not None and i < len(request_ids) else None
        if rid is None:
            raise ValueError(
                f"pone: image row {i} needs a restart from 0 and the call carries no request id (prefill_request_ids)"
            )
        request_restart_from_zero(rid)
        gen_log(
            f"pone: request {rid} (user {phys[i]}): vLLM's prefix hit hides images P would compute: restarted from position 0 with every image"
        )
    return rejected


def place(gen, toks, starts, ends, empty_slots, request_ids=None, totals=None):
    """users of the rows of one P-only prefill call: a continuation keeps the user its request is bound to (by request id, else by the token prefix the tracker recorded); a new request
    on a reserved APC hit takes the reserved user; any other new request claims a free user that no hit reserved. -> (phys, starts, hit rows) with the effective starts (a continuation
    resumes at P's own position, which is behind vLLM's start when an earlier piece was cut before an image span; a lost start -> own blocks or 0) and the row indices that start on a
    prefix hit (the vision state of the user's previous request must not survive them).
    """
    PF.refresh()
    N = len(ends)
    pp = gen.pp
    avoid = gen.paged.idx.reserved_all() if getattr(gen, "paged", None) is not None else set()
    phys, eff, hits = [None] * N, list(starts), set()
    ctx = None  # (DSV41_PONE_PLACEMENT=ctx: the live context per user, read once a call, updated by each new claim)
    for i in range(N):
        st, slot = int(starts[i]), int(empty_slots[i])
        rid = request_ids[i] if request_ids is not None and i < len(request_ids) else None
        p = pp.user_of(rid) if rid is not None else None
        if p is None and st > 0 and rid is None:
            p = gen.inprog.find(st, toks[i, :st], exclude=[q for q in phys if q is not None])
        if p is not None and pp.reported(p) == st:  # a continuation (vLLM's start is where it believes the request is)
            gen.slots.bind(slot, p)
            gen.slots.live.add(p)
            phys[i], eff[i] = p, pp.position(p)
            continue
        if p is not None:  # its P state is not at st: the request starts a new life (abort + own blocks)
            gen_log(f"pone: request {rid} on user {p} at {st}, its P state ends at {pp.position(p)}: restarted")
            pp.abort(p)
            if hasattr(gen.m, "release_user"):
                gen.m.release_user(p)
            gen.slots.live.discard(p)
        if st > 0 and getattr(gen, "paged", None) is not None and rid is not None:
            plan = gen.paged.idx.reservation(rid)
            if plan is not None and plan.hit_tokens == st and plan.user not in gen.slots.live and plan.user not in phys:
                gen.slots.bind(slot, plan.user)
                gen.slots.live.add(plan.user)
                phys[i] = plan.user
                hits.add(i)
                continue
        if st > 0:
            rr = _resume_from_own_blocks(gen, i, rid, toks[i], None if totals is None else totals[i], st)
            if rr is not None:
                gen.slots.bind(slot, rr[0])
                gen.slots.live.add(rr[0])
                phys[i], eff[i] = rr
                hits.add(i)
                continue
            gen_log(
                f"pone: piece at {st} of request {rid} has no P state and no cached prefix: computed from position 0"
            )
            eff[i] = 0
        new_len = int(totals[i]) if totals is not None else int(ends[i])
        if ctx is None and placement() != "count":
            ctx = live_context(gen)
        phys[i] = _claim_new(gen, slot, set(avoid) | {x for x in phys if x is not None}, new_len, ctx)
    if len(set(phys)) != N:
        raise ValueError(f"pone: duplicate users {phys} for slots {empty_slots}")
    return phys, eff, hits


PLACEMENTS = ("count", "ctx", "fit")


def placement():
    """DSV41_PONE_PLACEMENT (read per call): ``count`` (default) = the rel7 adapter's choice below (claim_balanced counts the PREFILLS in progress per row;
    decoding users do not count, so a new prompt can land next to a long decoder while another row is empty); ``ctx`` = audit-base's PLACEMENT rule
    (state/pone_audit-base_to_sched.md 12-03 20:28Z): the row with the smallest total live context among rows with a free user (SlotTable.claim_least_context);
    ``fit``: the row that gives the smallest busiest row after the admission, ties to the heaviest such row (best fit). APC hits keep their reserved user in
    every mode (no cross-row copy at B=8)."""
    v = os.environ.get("DSV41_PONE_PLACEMENT", "count").strip().lower()
    if v not in PLACEMENTS:
        raise ValueError(f"DSV41_PONE_PLACEMENT={v!r}: one of {PLACEMENTS}")
    return v


def live_context(gen):
    """{physical user: tokens it holds or will hold} over the live users: the token book (prompt + every token fed in decode) or, for a prompt still in
    prefill on P, its whole length (the life's total)"""
    out = {}
    book = getattr(gen, "book", None)
    lives = gen.pp.lc.lives if getattr(gen, "pp", None) is not None else {}
    for q in gen.slots.live:
        n = int(book.n[q]) if book is not None else 0
        life = lives.get(int(q))
        out[int(q)] = max(n, int(life.total)) if life is not None else n
    return out


def apc_free_pages(gen):
    """{mesh row: free APC pages} of the paged prefix cache's block index (the ctx / fit tie-break), or None (no paged cache, or
    DSV41_PONE_PLACEMENT_TIE=row: the lowest row, the first version)"""
    if os.environ.get("DSV41_PONE_PLACEMENT_TIE", "pages").strip().lower() == "row":
        return None
    idx = getattr(getattr(gen, "paged", None), "idx", None)
    if idx is None or not hasattr(idx, "stats"):
        return None
    try:
        return {r: int(row["pages_free"]) for r, row in enumerate(idx.stats()["rows"])}
    except Exception:  # noqa: BLE001 (a tie-break input never fails a placement)
        return None


def hold_users(gen, now=None):
    """placement (c) "ctxhome" (coordinator 12-04): the free users whose request finished in the last DSV41_PONE_PLACEMENT_HOLD_S seconds (default 3;
    0 = off): that conversation's next turn hits only on their row (no cross-row copy), so a new request without a hit takes one of them only
    when no other free user is left"""
    hold = float(os.environ.get("DSV41_PONE_PLACEMENT_HOLD_S", "3") or 0)
    pp = getattr(gen, "pp", None)
    if hold <= 0 or pp is None or not getattr(pp, "released_at", None):
        return set()
    now = time.monotonic() if now is None else now
    for u in [u for u, t in pp.released_at.items() if now - t >= hold or u in gen.slots.live]:
        del pp.released_at[u]  # (expired, or the user is taken again: by its own next turn or by another request)
    return set(pp.released_at)


def _bucket_key(gen, U):
    """DSV41_QW292_PLACE=1 (default off) with load-based decode traces: the placement key 'decode bucket after the admission' (SlotTable.bucket_after),
    ranked right after the held users, so that a new request does not raise the in-row index of the live set while a lower free user exists
    (a round runs the smallest trace that covers the highest in-row index of any live user). None otherwise."""
    sets = getattr(gen, "spec_bucket_sets", None)
    if not U or not sets or os.environ.get("DSV41_QW292_PLACE", "0") != "1":
        return None
    sw = os.environ.get("DSV41_QW292_PLACE_FILE")
    if sw:  # live switch (A/B inside one boot): a file holding 0 = the shipped placement
        try:
            with open(sw) as f_:
                if f_.read().strip() == "0":
                    return None
        except OSError:
            pass
    return gen.slots.bucket_after(U, sorted(sets) + [U])


def _claim_new(gen, slot, avoid, new_len=0, ctx=None):
    """a free user for a new request: the rel7 adapter's choice (lowest in-row index when decode / slot buckets are on, else balanced over the rows when the rows have few prefill slots, else
    the slot's own user), minus the users reserved for APC hits; DSV41_PONE_PLACEMENT=ctx: the least-context row (``placement``)
    """
    U = getattr(gen, "U", None)
    ukey = _bucket_key(gen, U)
    if U and ctx is not None:
        rows = {}
        for q, n in ctx.items():
            if q in gen.slots.live:
                rows[q // U] = rows.get(q // U, 0) + int(n)
        mode = placement()
        free = apc_free_pages(gen)
        held = hold_users(gen)
        p = gen.slots.claim_least_context(
            slot, ctx, U, avoid, new_len=new_len, fit=mode == "fit", row_free=free, hold_users=held, ukey=ukey
        )
        gen_log(
            f"pone placement {mode}: a new request of {int(new_len)} tokens -> user {p} (row {p // U}); live context per row before {dict(sorted(rows.items()))}; free APC pages {free}; held users {sorted(held)}"
        )
        return p
    load = {}
    for p_ in gen.inprog.users:
        load[p_ // U if U else 0] = load.get(p_ // U if U else 0, 0) + 1
    m = gen.m
    if (getattr(gen, "bucketing", False) or (hasattr(m, "slot_buckets_active") and m.slot_buckets_active())) and U:
        return gen.slots.claim_packed(slot, load, U, avoid)
    Up = getattr(m, "Up", None)
    if U and Up and Up < U:
        return gen.slots.claim_balanced(slot, load, U, avoid, ukey=ukey)
    return gen.slots.claim([slot], avoid)[0]


def _text_continuation(pp, book, request_ids, starts):
    """Skip the vision fence only on the same live text stream on CQ0."""
    if getattr(pp, "graph", None) is None or not pp.inflight() or book is None or book.seqs:
        return False
    if request_ids is None or len(request_ids) != 1 or starts is None or len(starts) != 1:
        return False
    user = pp.user_of(request_ids[0])
    return user is not None and pp.lc.state(user) == PREFILL and int(starts[0]) == pp.reported(user)


def prefill_forward(
    gen,
    tokens,
    ends,
    empty_slots,
    start_pos,
    device_sampling,
    sampling_params=None,
    mm=None,
    prefill_final=None,
    prefill_total=None,
    request_ids=None,
):
    """Place requests, run the graph and publish only committed final rows."""
    import torch

    from ..upstream.flash.tt import vllm_state as VS

    PF.refresh()
    N = len(ends)
    ends = [int(e) for e in ends]
    starts = (
        [int(x) for x in (start_pos.tolist() if hasattr(start_pos, "tolist") else start_pos)]
        if start_pos is not None
        else [0] * N
    )
    toks = tokens.reshape(N, -1)
    rows_mm = [gen._mm_row(mm, i) for i in range(N)]
    spans = [gen._mm_spans(mm, i) for i in range(N)]
    img_rows = [i for i in range(N) if rows_mm[i][0] is not None or spans[i]]
    if img_rows and not images_enabled():
        raise NotImplementedError(
            "DSV41_PONE=1: image prefill on P is off (DSV41_PONE_IMAGES=0 until the store / apc / tail tracks land; PLAN.md J)"
        )
    if empty_slots is None:
        used = {gen.slots.phys[s] for s in range(gen.max_num_seqs) if gen.slots.phys[s] in gen.slots.live}
        empty_slots = [s for s in range(gen.max_num_seqs) if gen.slots.phys[s] not in used][:N]
    finals = [bool(f) for f in prefill_final] if prefill_final is not None and len(prefill_final) == N else None
    totals = [int(x) for x in prefill_total] if prefill_total is not None and len(prefill_total) == N else None
    t0 = time.perf_counter()
    phys, eff, hits = place(gen, toks, starts, ends, [int(s) for s in empty_slots], request_ids, totals)
    if AS.TL:
        AS.tl_mark("pf_t0", t0)
        AS.tl_mark("pf_placed")
    items = [PItem(phys[i], toks[i], eff[i], ends[i]) for i in range(N)]
    total_map = {phys[i]: (totals[i] if totals is not None else ends[i]) for i in range(N)}
    vis_map, skipped, noc_users, restart = None, set(), None, set()
    book = getattr(gen, "vbook", None)
    if images_enabled() and (
        img_rows or (book is not None and not _text_continuation(gen.pp, book, request_ids, start_pos))
    ):
        from ..upstream.flash.tt import p_vision as PV

        live = {p for p in phys if gen.pp.lc.state(p) in (BOUND, PREFILL)}
        got = PV.prepare_step(
            book,
            [tuple(it[:4]) for it in items],
            rows_mm,
            {phys[i]: spans[i] for i in range(N)},
            [gen._mm_salt(mm, i) for i in range(N)],
            hits,
            live,
            p_inflight=gen.pp.inflight() > 0,
            sync=gen.pp.drain,
            log=gen_log,
        )
        # (items, skipped, seqs), or (items, skipped, rejected, seqs) since vis 7d7eab69ec8: ``rejected`` = a new image request on a vLLM prefix hit
        # P cannot honour (vLLM stripped the pixels of images P would compute: the 10-31 bug). Such a row computes nothing; the plugin restarts the
        # request from position 0 with every image (``prefix_hooks.request_restart_from_zero``; coordinator 12-03, state/pone_sched_to_vis.md)
        cut, skipped, seqs = got[0], got[1], got[-1]
        restart = _request_restarts(got[2] if len(got) == 4 else set(), request_ids, phys)
        items = [PItem(p, t, st, e, None if e >= ends[i] else ends[i]) for i, (p, t, st, e) in enumerate(cut)]
        vis_map = {phys[i]: seqs.get(phys[i]) for i in img_rows}
        vis_map.update({p: q for p, q in seqs.items() if p in phys})
        # the binding of an image request: nocommit unless image keys (rel7's DSV41_APC_IMG_KEYS, the vision track's bind_policy)
        noc_users = {phys[i] for i in img_rows if PV.bind_policy(spans[i], rows_mm[i][0])["nocommit"]}
    # a piece that does not end its prompt must end on the resume grid, whatever cut it: vLLM rolls a piece back to the FIRST token of an image whose encoder output is not cached
    # (an arbitrary offset that is not "inside" the span, so the span cut above leaves it), P would stop there and the request's next piece would start off the grid (the customer's
    # 362,775-token image request: the next chunk's first key-slab entry 58653 was not a multiple of 256, an assertion that stopped the engine). The piece is cut to the grid below
    # its end; vLLM's next piece (at its own end) resumes at P's position (``reported``); a piece with nothing to compute below its end is skipped like an image cut.
    for i, it in enumerate(items):
        if i in skipped or i in restart:
            continue
        if it.end >= total_map[it.user] or it.end % PIECE_GRID == 0:
            continue
        c = it.end // PIECE_GRID * PIECE_GRID
        gen.pp.stats["grid_cuts"] += 1
        gen_log(
            f"pone: piece [{it.start}, {it.end}) of user {it.user} does not end on the {PIECE_GRID} grid: "
            f"{'nothing to compute below it' if c <= it.start else f'shortened to [{it.start}, {c})'}"
        )
        if c <= it.start:
            skipped.add(i)
        else:
            items[i] = PItem(it.user, it.tokens, it.start, c, it.reported if it.reported is not None else ends[i])
    final_map = {
        it.user: (finals[i] if finals is not None else it.end >= total_map[it.user]) and it.end >= total_map[it.user]
        for i, it in enumerate(items)
    }
    rid_map = {phys[i]: request_ids[i] for i in range(N)} if request_ids is not None and len(request_ids) == N else None
    samp = VS.row_sampling(sampling_params, N) if device_sampling else None
    sampled = [] if samp is None else [i for i in range(N) if not VS.row_is_greedy(samp[0][i], samp[1][i])]
    new_life = [
        i
        for i in range(N)
        if gen.pp.lc.state(phys[i]) in ("FREE", "DECODE")
        or (rid_map is not None and gen.pp.lc.life(phys[i]).rid != rid_map[phys[i]])
    ]
    if samp is not None:
        for i in new_life:
            if samp[3][i] is not None:
                gen.gens[phys[i]] = torch.Generator().manual_seed(int(samp[3][i]))
            else:
                gen.gens.pop(phys[i], None)
    want_logits = (not device_sampling) or bool(sampled)
    pa = getattr(gen.m, "apc_paged", None) if getattr(gen, "paged", None) is not None else None
    if (
        pa is not None and os.environ.get("DSV41_APC_LITERAL", "0") == "1"
    ):  # (the request id + salt the APC binding of ``backend.begin`` keys its chain with, as the rel7 path)
        for i, p in enumerate(phys):
            pa.set_info(
                p,
                spans[i],
                gen._mm_salt(mm, i),
                request_ids[i] if request_ids is not None and i < len(request_ids) else None,
            )
    run = [it for i, it in enumerate(items) if i not in skipped and i not in restart]
    if run:
        if AS.TL:
            AS.tl_mark("pf_run0")
        res = gen.pp.run(run, total_map, final_map, rid_map, vis_map, want_logits, nocommit=noc_users)
        if AS.TL:
            AS.tl_mark("pf_run1")
        # (A-10: rows whose request P handed back to the plugin for a restart from 0 computed nothing: like the vis-rejected rows)
        restart = set(restart) | {i for i in range(N) if phys[i] in getattr(gen.pp, "restarted", ())}
        # (pone wire hunk, rr: rows handed back to retry later (PBusy) computed nothing either: their token dropped, the request re-queued)
        restart |= {i for i in range(N) if phys[i] in getattr(gen.pp, "retried", ())}
    else:
        res, gen.pp.last = {}, {"skipped": len(skipped), "restart": len(restart)}
    for i in restart:  # (nothing computed; the plugin drops this row's token and preempts the request)
        res[phys[i]] = (0, None)
    # skipped pieces: nothing computed (the plugin discards the token of a non-final piece; vLLM's next piece starts at its end)
    for i in skipped:
        p = phys[i]
        res[p] = (0, None)
        if gen.pp.lc.state(p) in (BOUND, PREFILL):
            gen.pp.bump(p, ends[i])
    for i, p in enumerate(phys):
        if i in skipped or i in restart:
            continue
        gen.book.set_prompt(p, toks[i, : items[i].end].reshape(-1))
        gen.inprog.update(
            p, items[i].end, toks[i]
        )  # (the decode step parks a user in prefill at its P end; decode_forward drops it once it decodes)
        if gen.spec is not None:
            gen.spec_has[p] = False
            if i in new_life:
                gen.spec_ok[p] = True
            if ends[i] > gen.spec_isl_max:
                gen.spec_ok[p] = False
    gen.timing["prefill"] = time.perf_counter() - t0
    gen._calls["prefill"] += 1
    if AS.TL:
        AS.tl_mark("pf_exit")
    # one line per prefill step (the bottleneck report parses it; ``prefill done in`` as the rel7 adapter's line)
    gen_log(
        f"DSV4.1 pone prefill done in {gen.timing['prefill']:.4f} s: users {phys} pieces {[(int(it.start), int(it.end)) for it in items]} "
        f"step {json.dumps(gen.pp.last, separators=(',', ':'))}"
    )
    every = int(os.environ.get("DSV41_PONE_STATS_EVERY", "256"))
    if every > 0 and gen.pp.stats["steps"] % every == 0:
        gen_log(
            f"DSV4.1 pone stats {json.dumps(gen.pp.stats, separators=(',', ':'))} lifecycle {json.dumps(gen.pp.lc.counts, separators=(',', ':'))}"
        )
    if device_sampling:
        first = [int(res[p][0]) for p in phys]
        for i in sampled:
            lg = res[phys[i]][1]
            if lg is not None:
                first[i] = VS.sample_from_logits(lg.float(), samp[0][i], samp[1][i], samp[2][i], gen._gen_for(phys[i]))
        return torch.tensor(first, dtype=torch.int32).reshape(N)
    vocab = next((int(res[p][1].numel()) for p in phys if res[p][1] is not None), 0)
    # The plugin validates width before discarding restarted final rows.
    if not vocab and finals and any(finals) and getattr(gen.pp, "graph", None) is not None:
        if all(not done or i in restart for i, done in enumerate(finals)):
            vocab = gen.m.args.vocab_size
    return (
        torch.stack([res[p][1] if res[p][1] is not None else torch.zeros(vocab) for p in phys])
        .float()
        .reshape(N, 1, -1)
    )
