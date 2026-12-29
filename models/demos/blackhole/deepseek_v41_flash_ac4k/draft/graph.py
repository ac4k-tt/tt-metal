# SPDX-License-Identifier: Apache-2.0
"""The MTP stages have one parameter set and one committed ring per model."""

import torch


class Ac4kDraft:
    """Own the fixed forward and the width-specific views that update its ring caches."""

    def __init__(self, model):
        self.model = model
        self.root = None
        self.max_pos = None
        self.proposals = None
        self.views = {}
        self.runners = {}

    def bind(self, n, max_pos):
        if self.root is None:
            root = self.model.weights.load_draft(self.model, n, max_pos)
            if getattr(root, "projection", None) is not None:
                from .builder import bind_blocks

                bind_blocks(root, self.model)
            self.root = root
            self.views[n] = self.root
            self.max_pos = max_pos
        elif max_pos != self.max_pos:
            raise ValueError("All proposal widths must share the draft context capacity")
        elif n not in self.views:
            if self.runners:
                raise RuntimeError("Configure all proposal widths before compiling the draft")
            self.views[n] = self.root.view_n(n)
        return self.views[n]

    def bind_proposals(self, packets=None, slot_page=None):
        """Bind the same input addresses to every sampling and greedy acceptance trace."""
        from .builder import ProposalGraph

        if self.proposals is None:
            self.proposals = ProposalGraph(self.model.md, self.root, packets, slot_page)
        elif self.proposals.packets is not packets or self.proposals.slot_page is not slot_page:
            raise ValueError("all proposal widths must share the same Engram packet and activity buffers")
        return self.proposals

    def replay(self):
        if self.proposals is None:
            raise RuntimeError("No independent Draft graph was bound")
        return self.proposals.replay()

    def seed(self, selected, lengths, first):
        """Run the normal proposal graph once after seeding the persistent rings."""
        from .history import read_seed, seed_inputs

        seed_inputs(self.proposals, selected, lengths, first, self.model.sink.taps.shard)
        return read_seed(self.model.md, self.replay(), self.model.U)

    def compile(self, spec, base):
        """Build all persistent buffers first. An incomplete set cannot be captured."""
        runners = spec.all_runners() if hasattr(spec, "all_runners") else (spec,)
        prepared = {}
        for runner in runners:
            if runner.drafter_root is not self.root or runner.verify is not self.model.verify:
                raise ValueError("Draft and Verify must be bound to the same model")
            if self.runners or runner.k in prepared:
                raise RuntimeError("A draft runner was already compiled for this width")
            prepared[runner.k] = runner
        for runner in prepared.values():
            runner.prepare(torch.zeros(runner.B, runner.n, dtype=torch.long), base)
        self.runners = prepared

    def capture(self, runner):
        if self.runners.get(runner.k) is not runner:
            raise RuntimeError("Capture requires a prepared draft view")
        if not runner.tr:
            runner.capture_tail()

    def close(self):
        for runner in self.runners.values():
            runner.release()
        if self.proposals is not None:
            self.proposals.close()
            self.proposals = None
        self.runners.clear()
        self.views.clear()
        self.root = self.max_pos = None
