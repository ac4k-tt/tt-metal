# SPDX-License-Identifier: Apache-2.0
"""Bind one five-position DSpark forward to the two per-slot acceptance outputs."""

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused
from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import b1_keep_alloc
from models.demos.blackhole.deepseek_v41_flash.tt.mtp import BLOCK


def capture(mesh, forward):
    """Return both the trace and its output. Never publish a failed capture."""
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        try:
            output = forward()
        finally:
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
    except BaseException:
        ttnn.release_trace(mesh, tid)
        raise
    return tid, output


def bind_blocks(drafter, model):
    """Build a single five-position graph before creating the width views."""
    from ..ops.moe.draft import DraftExperts
    from .blocks import DraftBlocks
    from .markov import supports_packet

    if not (drafter.U in (1, 2, 4) and drafter._compact_state() and isinstance(drafter.embed_w, ttnn.Tensor)):
        return
    if not all(isinstance(layer.moe.decode, DraftExperts) for layer in drafter.layers):
        return
    if not DraftBlocks.compatible(drafter):
        return
    model.weights._extend_draft_sinks(drafter, model.weights.draft_sinks)
    drafter._kv_gamma()
    drafter.blocks = DraftBlocks(
        drafter, model.weights.draft_mixes, scratch=getattr(model.verify, "block_workspace", None)
    )
    if supports_packet(drafter):
        from ..ops.draft_selection import DraftSelection

        drafter.packet_head = DraftSelection(model.md, drafter.U, drafter.head_m, drafter.embed_m, *drafter._conf_bf())


def proposal_packet(drafter, token, frontier):
    """The captured graph only needs five IDs and five quantized scores per slot."""
    if getattr(drafter, "packet_head", None) is not None:
        tokens, hidden = drafter.blocks.run(drafter, token, frontier)
        if draft_fused.flag("DSV41_DRAFT_NORMS") and draft_fused.row_norm_ok(hidden, 5 * drafter.U):
            logits = drafter.projection.run(hidden, gamma=drafter.norm_w)
        else:
            logits = drafter.projection.run(drafter.normalize(hidden))
        return drafter.packet_head(tokens, hidden, logits)
    _, ids = drafter.draft_full(token, frontier)
    return ttnn.concat([ttnn.reshape(ids, [1, BLOCK * drafter.U]), drafter.conf_q], dim=1)


class ProposalGraph:
    """The latest history is already in the three rings. K has no effect on this graph."""

    def __init__(self, mesh, drafter, packets=None, slot_page=None):
        from ..ops import collectives

        self.packets = packets
        self.slot_page = slot_page
        self.gather = collectives._plan(mesh, 0) if packets is not None else None
        self.mesh = mesh
        self.drafter = drafter
        self.token, self.frontier = b1_keep_alloc(mesh, drafter.U)
        self.trace_id = self.output = None

    def forward(self):
        # The fixed proposal trace consumes the active flags written by L0.
        # Leave standalone Draft and prompt replay outside this binding.
        layers = self.drafter.layers if self.slot_page is not None and self.drafter.blocks is None else ()
        for layer in layers:
            layer.moe.decode.draft_slots = self.slot_page
        try:
            packet = proposal_packet(self.drafter, self.token, self.frontier)
        finally:
            for layer in layers:
                layer.moe.decode.draft_slots = None
        # Each DP shard of both Engram layers needs the IDs of every
        # source. Keep a stable destination across captures and K changes.
        if self.gather is not None:
            self.gather.run(self.mesh, packet, self.packets, 1, 1, 8 * BLOCK * self.drafter.U, False)
        return packet

    def capture(self):
        if self.trace_id is None:
            self.trace_id, self.output = capture(self.mesh, self.forward)

    def replay(self):
        if self.trace_id is None:
            raise RuntimeError("Draft must be captured before replay")
        ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=False)
        return self.output

    def close(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.mesh, self.trace_id)
            self.trace_id = self.output = None
