# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run one verification block, publish acceptance, and submit at most one Draft."""

import os

import torch

import ttnn

from ..upstream.flash.tt import admit_shadow, host1, hostloop_tl, hostopt


def _play(runner, trace):
    if runner._parts:
        runner._replay_parts(trace)
        return
    if hostloop_tl.ON:
        hostloop_tl.mark("p0")
    ttnn.execute_trace(runner.md, trace, cq_id=0, blocking=False)
    if hostloop_tl.ON:
        hostloop_tl.mark("p0x")


def _wait(event, mesh):
    """Run the usual admission work while waiting for the host-visible result."""
    if host1.GC.active:
        host1.GC.safe_point()
    token = admit_shadow.round_shadow() if admit_shadow.ON else None
    if event is None:
        ttnn.synchronize_device(mesh)
    else:
        ttnn.event_synchronize(event)
    if token is not None:
        admit_shadow.round_waited(token)
    if host1.GC.active:
        host1.GC.set_phase("post")


def _upload_limits(runner, force):
    # Resolving a grammar callback may lower the cap for this round.
    runner.dec.set_force(-1 if force is None else force)
    runner.dec.set_cap(runner.accept_cap)


def _sample(runner, force, mask, late):
    if not runner.sampled:
        raise ValueError("Sampled rows require the in-trace sampler")
    if mask is not None:
        if not runner.mask_on:
            raise ValueError("Grammar masks require DSV41_STRUCTURED_SPEC=1 and the in-trace sampler")
        if runner.sample_cfg is None:
            # Even a greedy request uses the masked sampler when constrained.
            runner.sample_cfg = dict(temperature=0.0, top_k=0, top_p=1.0, gens=torch.Generator().manual_seed(0))
    if late:
        _play(runner, runner.tid_a)
        runner._set_sample_params()
        if mask is not None:
            runner.dec.set_mask(mask() if callable(mask) else mask)
        _upload_limits(runner, force)
    else:
        if mask is not None:
            runner.dec.set_mask(mask)
        runner._set_sample_params()
        _play(runner, runner.tid_a)

    if mask is not None:
        event = runner.dec.take_mask_event()
        if event is not None:
            ttnn.wait_for_event(0, event)
    (runner.tid_sm if mask is not None else runner.tid_s).replay()
    runner.sample_stats["rows"] += 1
    if runner.split_tail:
        ttnn.execute_trace(runner.md, runner.tid_b1, cq_id=0, blocking=False)
        return runner.pack_b1
    ttnn.execute_trace(runner.md, runner.tid_b, cq_id=0, blocking=False)
    return runner.pack_b


def _split_readback(runner, packet, lazy, sampled):
    """Read target IDs and accepted counts while the five-token proposal runs on CQ0."""
    targets = runner._rb_issue(packet)
    ready = ttnn.record_event(runner.md, 0)
    if runner.verify is not None:
        proposals = runner.m.draft.replay()
    else:
        ttnn.execute_trace(runner.md, runner.tid_b2, cq_id=0, blocking=False)
        proposals = runner.pack_b2
    runner._tail_pack = proposals
    runner._tail = runner._rb_issue(proposals), ttnn.record_event(runner.md, 0)
    if runner.verify is not None and not sampled:
        # Direct greedy Verify never ran the sampled admission or GC callbacks.
        ttnn.event_synchronize(ready)
    else:
        _wait(ready, runner.md)
    rows = torch.stack([part.to_torch().reshape(-1) for part in targets]).long()
    ids = rows[:, : runner.T].reshape(runner.B, runner.n)
    counts = rows[:, runner.T : runner.T + runner.U].reshape(runner.B)
    return ids, counts, None if lazy else runner.finish_tail()


def execute_round(runner, tokens, base, force, lazy_tail):
    """Both paths issue the same block feed, respect the same caps, and commit exactly once."""
    if runner._tail is not None:
        runner.finish_tail()
    mask = runner.grammar_packed
    sampling_requested = runner.sample_cfg is not None or mask is not None
    prefed = runner.__dict__.pop("_prefed", False)
    if not runner.__dict__.pop("_started", False):
        runner._round_start(base, sampled=sampling_requested)

    late = sampling_requested and runner.split_tail and os.environ.get("DSV41_SPLIT_LATE_PARAMS", "0") == "1"
    if not late:
        if callable(mask):
            runner.grammar_packed = mask = mask()
        _upload_limits(runner, force)

    if runner._parts:
        runner._feed_ctrl(tokens, base, upload=not prefed)
    else:
        runner._feed(tokens, base)
    sample = runner.sample_cfg is not None or mask is not None
    if sample:
        packet = _sample(runner, force, mask, late)
    else:
        _play(runner, runner.tid)
        packet = runner.pack_mono

    if runner.verify is not None or (sample and runner.split_tail):
        result = _split_readback(runner, packet, lazy_tail, sample)
        if "_pf_chk" in runner.__dict__:
            runner._pf_check(tokens, base)
        if runner.verify is not None:
            runner.verify.state.record_acceptance(runner.verify.ctrl.data, result[1])
        return result
    # The ordinary paged decoder packs acceptance and proposals together.
    if hostopt.on("READBACK"):
        parts = runner._rb_issue(packet)
        _wait(None, runner.md)
        return runner._rb_finish(parts)
    _wait(None, runner.md)
    return runner._readback(packet)
