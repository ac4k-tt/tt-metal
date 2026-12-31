# SPDX-License-Identifier: Apache-2.0
"""A static forward schedule, independent of slot activity and proposal width."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from operator import index
from typing import NamedTuple

from ..config import VERIFY_KS, verify_rows
from .control import SlotControl

NAMES = (
    "VerifyL0",
    "Engram",
    "AttnFront",
    "QKVPost",
    "Compressor",
    "Indexer",
    "Attention",
    "AttnOutput",
    "FFNFront",
    "MoE",
    "FFNPost",
    "LMHead",
)
CALLS = (1, 2, 39, 40, 4, 8, 40, 40, 40, 40, 40, 1)
KV = (2, 8, 14, 20)
SELECT = KV + (24, 28, 32, 36)
ENGRAM = (1, 14)
TAPS = (37, 38, 39)


class Layer(NamedTuple):
    index: int
    calls: tuple[str, ...]
    kv_source: int | None
    id_source: int | None
    tap: bool


def _schedule():
    kv_source = id_source = None
    for layer in range(40):
        calls = []
        if layer in ENGRAM:
            calls.append("Engram")
        calls.extend(("VerifyL0" if layer == 0 else "AttnFront", "QKVPost"))
        if layer in KV:
            calls.append("Compressor")
            kv_source = layer
        if layer in SELECT:
            calls.append("Indexer")
            id_source = layer
        calls.extend(("Attention", "AttnOutput", "FFNFront", "MoE", "FFNPost"))
        if layer == 39:
            calls.append("LMHead")
        yield Layer(layer, tuple(calls), kv_source, id_source, layer in TAPS)


@dataclass(frozen=True)
class Graph:
    max_num_seqs: int
    layers = tuple(_schedule())

    def __post_init__(self):
        verify_rows(self.max_num_seqs)
        counts = Counter(op for layer in self.layers for op in layer.calls)
        if counts != dict(zip(NAMES, CALLS, strict=True)):
            raise RuntimeError(f"bad Verify schedule {counts}")

    @property
    def slots(self):
        return self.max_num_seqs // 4

    @property
    def rows(self):
        return verify_rows(self.max_num_seqs)

    def plan(self, k, masks):
        if type(k) is not int or k not in VERIFY_KS or len(masks) != 4:
            raise ValueError("expected K=3 or 5 and four DP masks")
        if any(type(m) is not int or not 0 <= m < 1 << self.slots for m in masks):
            raise ValueError("invalid slot mask")
        return tuple(tuple((k + 1) if mask & (1 << u) else 0 for u in range(self.slots)) for mask in masks)

    def bind(self, operators):
        """Resolve every call at startup. Each factory returns a zero-argument device launch."""
        if set(operators) != set(NAMES):
            raise ValueError(f"missing or unknown operators: {set(NAMES) ^ set(operators)}")
        calls = []
        for layer in self.layers:
            for name in layer.calls:
                fn = operators[name](self, layer)
                if not callable(fn):
                    raise TypeError(f"unbound L{layer.index} {name}")
                calls.append(fn)
        return tuple(calls)


class Ac4kVerify:
    """Capture pre-bound programs once. All tensor allocation belongs to the caller."""

    def __init__(
        self,
        mesh,
        graph,
        operators,
        upload_controls,
        logits,
        *,
        state,
        control,
        taps,
        cq_id=0,
        prepare_phrases=None,
        draft_packets=None,
        slot_page=None,
    ):
        import ttnn

        self.mesh, self.graph, self.cq = mesh, graph, cq_id
        self.ctrl, self.upload_controls, self.logits = SlotControl(graph), upload_controls, logits
        self.state, self.control, self.taps = state, control, taps
        self._compiled = False
        self.masks = ((1 << graph.slots) - 1,) * 4
        self.offered_rows = None
        self.prepare_phrases = prepare_phrases
        self.draft_packets = draft_packets
        self.slot_page = slot_page
        self.transfer = None
        self.launches = graph.bind(operators)
        self.trace_id = None
        self.tt = ttnn

    @contextmanager
    def active_users(self, physical_ids, *, num_valid_drafts=None):
        """Scope scheduler offers to physical slots. Nested prompt replay uses its own full blocks."""
        previous = self.masks, self.offered_rows
        users = tuple(map(index, physical_ids))
        masks = [0] * 4
        offered = None if num_valid_drafts is None else [0] * self.graph.max_num_seqs
        for p in users:
            group, slot = divmod(p, self.graph.slots)
            if not 0 <= group < 4 or masks[group] & (1 << slot):
                raise ValueError("scheduler supplied an invalid or repeated user")
            masks[group] |= 1 << slot
        if offered is not None:
            for p, nv in zip(users, num_valid_drafts, strict=True):
                nv = index(nv)
                if not 0 <= nv <= 5:
                    raise ValueError("expected zero to five valid drafts per active slot")
                offered[p] = nv + 1
        self.masks, self.offered_rows = tuple(masks), offered
        try:
            yield
        finally:
            self.masks, self.offered_rows = previous

    def block(self, tokens, base):
        """Map the scheduler's dense [B_max, K+1] block into physical slot order."""
        import torch

        b, n = tokens.shape
        if b != self.graph.max_num_seqs or n not in (4, 6) or base.shape != (b,):
            raise ValueError("expected one K=3/5 input block and start per physical slot")
        if self.transfer is None:
            ids = torch.nn.functional.pad(tokens, (0, 6 - n))
        else:
            # Only seed IDs travel in the host packet. The previous Draft
            # replay has already enqueued the other five positions on CQ0.
            ids = tokens.new_zeros((b, 6))
            ids[:, 0] = tokens[:, 0]
        ids = ids.view(4, self.graph.slots, 6)
        positions = base.view(4, self.graph.slots, 1) + torch.arange(6)
        self(n - 1, self.masks, ids, positions, blocking=False)
        if self.transfer is not None:
            self.transfer.mirror(tokens, self.ctrl.data)

    def accept(self, counts):
        import torch

        u = self.graph.slots
        active = torch.tensor(self.masks)[:, None].bitwise_right_shift(torch.arange(u)) & 1
        self.commit(counts.view(4, u) * active)

    def _inputs(self, k, masks, tokens, positions, *, history=None, offered_rows=None):
        counts = self.ctrl.update(k, masks, tokens, positions, offered_rows=offered_rows)
        pages = self.ctrl.data.numpy().reshape(4, self.graph.rows, 32)
        pages[:, 1, 1] = (1, 2, 3, 4) if self.transfer is not None else 0
        self.upload_controls(self.ctrl.data, masks, counts, self.cq, history=history)

    def _idle(self):
        import torch

        empty = torch.zeros(4, self.graph.slots, 6, dtype=torch.int32)
        self._inputs(5, (0,) * 4, empty, empty)
        return empty[..., 0]

    def _forward(self):
        # This input stage precedes the model layers in the
        # same trace. Standalone graph callers may supply ready phrase pages.
        if self.prepare_phrases is not None:
            self.prepare_phrases()
        for launch in self.launches:
            launch()

    @property
    def compiled(self):
        return self._compiled

    def compile(self):
        """Compile both the forward and the separate commit before any trace exists."""
        if not self._compiled:
            accepted = self._idle()
            self._forward()
            self.commit(accepted)
            self.tt.synchronize_device(self.mesh)
            self._compiled = True

    def capture(self):
        """Capture only the forward, once per service. Idle rows leave model state intact."""
        if self.trace_id is not None:
            return
        self.compile()
        # Restore the forward control rows after the commit compilation pass.
        self._idle()
        tid = self.tt.begin_trace_capture(self.mesh, cq_id=self.cq)
        try:
            try:
                self._forward()
            finally:
                self.tt.end_trace_capture(self.mesh, tid, cq_id=self.cq)
            self.tt.synchronize_device(self.mesh)
        except BaseException:
            self.tt.release_trace(self.mesh, tid)
            raise
        self.trace_id = tid

    # Keep the v0.28.2 integration call sites for external runners.
    prepare = compile
    warmup = capture

    def commit(self, accepted):
        self.state.commit(self.ctrl.data, accepted, cq_id=self.cq)

    def __call__(self, k, masks, tokens, positions, *, history=None, blocking=True):
        if self.trace_id is None:
            raise RuntimeError("capture required")
        self._inputs(k, masks, tokens, positions, history=history, offered_rows=self.offered_rows)
        self.tt.execute_trace(self.mesh, self.trace_id, cq_id=self.cq, blocking=blocking)
        return self.logits

    def close(self):
        if self.trace_id is not None:
            self.tt.release_trace(self.mesh, self.trace_id)
            self.trace_id = None
