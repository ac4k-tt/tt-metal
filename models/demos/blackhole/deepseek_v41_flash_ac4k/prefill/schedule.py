# SPDX-License-Identifier: Apache-2.0
"""Request-level scheduling for AC4K's two prefill graphs."""

import os
import time
from collections import deque
from dataclasses import dataclass

from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as pd
from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire
from models.demos.blackhole.deepseek_v41_flash.tt.vllm_state import SlotTable

# The P model's 1024-token geometry assigns 256 positions to each TP8 group.
GROUPS = 4
WIDTH = 256
HIT = 512
WINDOW = 128


class AdaptiveSlots(SlotTable):
    """Keep live continuations and outstanding APC hits out of a cold admission."""

    def dodge(self, logical, avoid):
        # The plugin can reassign the old logical slot of a partial request
        # to a newcomer ahead of the continuation in the same call. The
        # release considers the caller's own slot a candidate unconditionally.
        # Move it to a free user before comparing the TP8 groups' loads.
        super().dodge(logical, self.live.union(avoid))
        if self.phys[logical] in self.live or self.phys[logical] in avoid:
            raise pd.PBusy(f"No free user for new prefill in logical slot {logical}")


@dataclass(frozen=True)
class PrefillPolicy:
    max_tokens: int = WIDTH
    min_groups: int = 1

    def __post_init__(self):
        if not 1 <= self.max_tokens <= WIDTH or not 1 <= self.min_groups <= GROUPS:
            raise ValueError(f"DP4 needs 1..{WIDTH} tokens and 1..{GROUPS} active groups")

    @classmethod
    def from_env(cls):
        return cls(
            max_tokens=int(os.environ.get("DSV41_AC4K_DP_MAX_TOKENS", str(WIDTH))),
            min_groups=int(os.environ.get("DSV41_AC4K_DP_MIN_GROUPS", "1")),
        )

    def plan(self, items, users_per_group, life, totals, finals, vis, rids=None, can_resume=None):
        """Pack at most one new text request per physical group in each replay.

        A P slot already in use owns its progress, even when a continuation
        would now fit. The indexer's causal origin is constant per trace,
        so each wave has one origin and distinct physical TP8 groups.
        """
        queues = {}
        seen, requests = set(), set()
        for item in items:
            u, start, end = int(item.user), int(item.start), int(item.end)
            if u in seen or not 0 <= u < GROUPS * users_per_group:
                raise ValueError(f"Duplicate or invalid prefill user {u}")
            seen.add(u)
            rid = rids.get(u) if rids is not None else None
            if rid is not None:
                if rid in requests or life.user_of(rid) not in (None, u):
                    raise ValueError(f"Duplicate or misplaced prefill request {rid}")
                requests.add(rid)
            total = int(totals.get(u, end)) if totals is not None else end
            final = bool(finals.get(u, end == total)) if finals is not None else end == total
            if (
                0 < total - start <= self.max_tokens
                and final
                and end == total
                and (vis is None or u not in vis)
                and life.state(u) == pd.FREE
                and (
                    start == 0
                    or (
                        start == HIT
                        and total - start >= WINDOW
                        and rid is not None
                        and can_resume is not None
                        and can_resume(u, rid, total)
                    )
                )
            ):
                if start not in queues:
                    queues[start] = [deque() for _ in range(GROUPS)]
                groups = queues[start]
                groups[u // users_per_group].append(item)

        waves = []
        assigned = set()
        for groups in queues.values():
            while sum(bool(group) for group in groups) >= self.min_groups:
                wave = tuple(group.popleft() for group in groups if group)
                waves.append(wave)
                assigned.update(int(item.user) for item in wave)
        return waves, [item for item in items if int(item.user) not in assigned]


class AdaptivePrefill(pd.PPrefill):
    """One request lifecycle, paged pool and prefix index for DP4 and SP4."""

    def __init__(self, model, driver, graph, policy):
        # The service constructs its P driver before the first admit.
        if driver.lc.lives or driver.inflight():
            raise RuntimeError("Install adaptive prefill before serving requests")
        super().__init__(
            driver.backend,
            driver.cap,
            release_user=driver.release_user,
            log=driver.log,
            chunk_vis=driver.chunk_vis,
            restart=driver.restart,
            retry=driver.retry,
        )
        self.model = model
        self.graph = graph
        self.policy = policy
        self.stats.update(dp4_replays=0, dp4_requests=0, dp4_tokens=0, dp4_hit_tokens=0, sp4_requests=0)

    def _can_resume(self, u, rid, total):
        if not getattr(self.graph, "hit", False):
            return False
        apc = self.model.apc_paged
        plan = apc.idx.reservation(rid)
        return (
            plan is not None
            and plan.hit_tokens == HIT
            and plan.user == u
            and plan.row == u // self.model.U
            and plan.xrow_src < 0
            and plan.halo_a >= 0
            and plan.halo_b >= 0
            and len(plan.key_slots) == 1
            and len(plan.page_ids) > 0
            and apc.rid.get(u) != rid
        )

    def _undo(self, user):
        self.abort(user)
        # The service normally releases pages separately, after pp.abort.
        if self.release_user is None:
            self.model.release_user(user)
        self.model.tap_n.pop(user, None)

    def _restore(self, apc, plans):
        """Finish the pinned prefix on CQ0 before releasing any halo slot."""
        for part in ("A", "B"):
            slots = {it.user // self.model.U: plan.halo_a if part == "A" else plan.halo_b for it, plan, _ in plans}
            apc.hs.run(part, "restore", 1, slots, self.graph.sink.halos)
        for item, plan, t0 in plans:
            apc.bcarry[item.user] = HIT
            apc.restore_host(item.user, plan, item.end, item.tokens)
            apc.restored_done(item.user, t0)

    def _run_wave(self, wave, rids, nocommit, want_logits):
        m = self.model
        store = pone_wire.inner_of(self.backend).store
        apc = getattr(m, "apc_paged", None)
        active, plans = [], []
        for item in wave:
            user, start, end = int(item.user), int(item.start), int(item.end)
            rid = rids.get(user) if rids is not None else None
            noc = nocommit is not None and user in nocommit
            self.lc.bind(user, rid, start, end, nocommit=noc)
            # Neither shape crosses a new 512-token boundary. There is
            # nothing to publish. Keep the binding through Decode.
            if apc is not None:
                t0 = time.perf_counter()
                bound = apc.begin(user, rid, start, end, noc)
                if start:
                    h, plan = bound
                    if h != start or plan is None:
                        # The reservation expired between placement and bind.
                        # The P driver will restart this user from zero.
                        self._undo(user)
                        continue
                    apc.restore_keys(user, plan, end)
                    plans.append((item, plan, t0))
            else:
                m.pool.release(user)
            if store.switch_halos is not None:
                store.switch_halos.drop(user)
            if start:
                m.pool.grow(user, end, store.reserve)
            else:
                m.pool.admit(user, end, store.reserve)
            active.append(item)
        if not active:
            return {}
        m.pool.sync_page_table()
        if plans:
            self._restore(apc, plans)
        out = self.graph.run(active, want_logits=want_logits)
        for item in active:
            u = int(item.user)
            self.lc.enqueue(u, item.start, item.end, True, reported=item.reported)
            self.lc.decoding(u)
            m.tap_n[u] = int(item.end)
        # The first-token read also drained earlier work on CQ0.
        self._inflight.clear()
        return out

    def _align_partials(self, items, totals, rids, vis):
        """Keep pieces on P's resume grid and keep padding out of draft taps.

        A preceding request can leave less than one block in a step. P's
        traced tail selects taps through start + chunk, even for a shorter
        non-final piece. End a shortened piece before the tail zone and
        leave room for a full padded chunk. As for the release's image cuts,
        vLLM sees the offered end while P tracks the actual progress.
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail

        ready, delayed = [], {}
        for it in items:
            u = it.user
            life = self.lc.life(u)
            rid = rids.get(u) if rids is not None else None
            if (
                life is not None
                and life.state in (pd.BOUND, pd.PREFILL)
                and (rid is None or rid == life.rid)
                and life.pos < it.start == life.reported
            ):
                # Direct callers can pass their previous end. vLLM's place()
                # normally makes this translation before the driver runs.
                it = it._replace(start=life.pos)
            total = totals.get(u, it.end) if totals is not None else it.end
            if it.end >= total:
                ready.append(it)
                continue
            step = self.cap.step_tokens
            limit = pd.p_max_seq() - step
            if it.end - it.start != step:
                limit = min(limit, total - p_tail.zone_rows())
            end = min(it.end, limit) // HIT * HIT
            if end == it.end:
                ready.append(it)
                continue
            reported = it.end if it.reported is None else it.reported
            if end > it.start and vis is not None and vis.get(u) is not None:
                from models.demos.blackhole.deepseek_v41_flash.tt import p_vision

                spans = [(offset, int(rows.shape[0])) for offset, rows in vis[u].spans]
                end = p_vision.piece_end(spans, end, align=HIT)
            if end > it.start:
                ready.append(it._replace(end=end, reported=reported))
                continue
            if life is not None:
                if life.state not in (pd.BOUND, pd.PREFILL) or (rid is not None and rid != life.rid):
                    raise pd.PLifecycleError(f"Cannot defer a different request on user {u}")
            elif rid is None or self.retry is None:
                raise pd.PBusy(f"Non-final piece for user {u} needs a retry hook or a resumable boundary")
            delayed[u] = (rid, it.start, reported)
        return ready, delayed

    def run(self, items, totals=None, finals=None, rids=None, vis=None, want_logits=False, nocommit=None):
        items = [pd.PItem(*it) for it in items]
        waves, _ = self.policy.plan(items, self.model.U, self.lc, totals, finals, vis, rids, self._can_resume)
        ready, delayed = self._align_partials(items, totals, rids, vis)
        result = self._run_ready(ready, waves, totals, finals, rids, vis, want_logits, nocommit)
        if not delayed:
            return result
        # PPrefill.run resets retried at its entry, so notify the plugin last.
        for u, (rid, start, reported) in delayed.items():
            if self.lc.state(u) == pd.FREE:
                self._retry_later(u, rid, start, pd.PBusy("Insufficient budget for a resumable P chunk"))
            else:
                self.bump(u, reported)
            result[u] = (0, None)
        return {it.user: result[it.user] for it in items}

    def _run_sp(self, items, totals, finals, rids, vis, want_logits, nocommit):
        result = super().run(items, totals, finals, rids, vis, want_logits, nocommit)
        self.stats["sp4_requests"] += len(items)
        if self.last["final"] and len(items) > 1:
            # P clears the event queue after first(), but a deferred read
            # covers only through the last finished request. In a multi-user
            # step, a later partial may still be writing on CQ0. Preserve a
            # fence for the next throttle, image upload or explicit drain.
            pending = 0
            for it in reversed(items):
                state = self.lc.state(it.user)
                if state == pd.DECODE:
                    break
                pending += int(state == pd.PREFILL)
            if pending:
                b = pone_wire.inner_of(self.backend)
                done = b.tt.record_event(b.md, 0)
                self._inflight.extend([done] * min(pending, self.cap.inflight))
                self.last["inflight"] = self.inflight()
        return result

    def _run_ready(self, items, waves, totals, finals, rids, vis, want_logits, nocommit):
        if not waves:
            return self._run_sp(items, totals, finals, rids, vis, want_logits, nocommit)

        self.retried, self.restarted = set(), set()
        results = {}
        replays = 0
        fresh = [it.user for it in items if self.lc.state(it.user) == pd.FREE]
        t0 = time.perf_counter()
        try:
            for wave in waves:
                out = self._run_wave(wave, rids, nocommit, want_logits)
                results.update(out)
                replays += int(bool(out))
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            dp = [it for it in items if it.user in results]
            # Include users whose reservations were lost, in caller order.
            rest = [it for it in items if it.user not in results]
            if rest:
                results.update(self._run_sp(rest, totals, finals, rids, vis, want_logits, nocommit))
            else:
                self.stats["steps"] += 1
                self.last = {
                    "chunks": 0,
                    "rows": 0,
                    "final": 0,
                    "enqueue_ms": 0.0,
                    "sync_ms": 0.0,
                    "waits": 0,
                    "pending": 0,
                    "inflight": 0,
                }
            result = {item.user: results[item.user] for item in items}
        except Exception:
            # A failed later wave or SP continuation returns no outputs for
            # earlier DP users either. Never undo another step's live slot.
            for user in fresh:
                if self.lc.state(user) != pd.FREE:
                    self._undo(user)
            raise

        valid = sum(int(it.end) - int(it.start) for it in dp)
        padded = replays * GROUPS * WIDTH
        self.stats["dp4_replays"] += replays
        self.stats["dp4_requests"] += len(dp)
        self.stats["dp4_tokens"] += valid
        self.stats["dp4_hit_tokens"] += sum(int(it.start) for it in dp)
        self.stats["chunks"] += replays
        self.stats["chunk_tokens"] += valid
        self.stats["pad_tokens"] += padded - valid
        self.stats["final_syncs"] += replays
        self.last["chunks"] += replays
        self.last["rows"] += padded
        self.last["final"] += len(dp)
        self.last.update(dp4_ms=round(elapsed_ms, 2), dp4_replays=replays, dp4_tokens=valid)
        self.stats["max_step_tokens"] = max(self.stats["max_step_tokens"], self.last["rows"])
        self.stats["max_step_chunks"] = max(self.stats["max_step_chunks"], self.last["chunks"])
        return result


def install(model, driver):
    """Construct the optional short graph while persistent buffers can still be allocated."""
    from ..config import profile

    if not profile().adaptive_prefill:
        return driver
    from .dp import DpPrefillGraph

    policy = PrefillPolicy.from_env()
    graph = DpPrefillGraph(model, pone_wire.inner_of(driver.backend))
    return AdaptivePrefill(model, driver, graph, policy)
