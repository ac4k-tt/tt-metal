# SPDX-License-Identifier: Apache-2.0
"""Commit the accepted prefix to the existing compressor histories after sampling."""

from dataclasses import replace


class VerifyState:
    def __init__(self, indexer, compressors, commit_history=None):
        import ttnn

        self.indexer = indexer
        self.commit_history = commit_history
        self.candidates = {}
        self.histories = {}
        for i in (2, 8, 14):
            source = compressors[i]
            prev = source.history.prev
            view = ttnn.reshape(prev, (1, 1, indexer.graph.slots, 1024))
            if view.buffer_address() != prev.buffer_address():
                raise ValueError(f"L{i} must commit in place to the prefill history")
            self.histories[i] = replace(source.history, prev=view)
            self.candidates[i] = source.outputs

    def commit_packet(self, packet):
        """Captured after acceptance and before Draft reads its persistent inputs."""
        from .compressor.operator import commit_sources

        commit_sources(self.candidates, self.indexer.indexer.ctrl, self.histories, packet=packet)

    def record_acceptance(self, control, accepted):
        """The device has committed the compressor. Only Engram's CPU history remains."""
        import torch

        graph = self.indexer.graph
        slots = graph.slots
        if accepted.dtype not in (torch.int32, torch.int64) or accepted.numel() != 4 * slots:
            raise ValueError("expected one integer acceptance count per slot")
        accepted = accepted.reshape(4, slots)
        pages = control.view(4, graph.rows, 32)
        widths = pages[:, 1, 4 : 4 + slots] & 255
        limits = pages[:, 2, :slots]
        live = torch.where(limits > 0, limits, widths)
        if ((live > 0) & ((accepted < 0) | (accepted >= live))).any():
            raise ValueError("expected the accepted draft count of every active slot")
        if self.commit_history is not None:
            self.commit_history(control, accepted)

    def commit(self, control, accepted, *, cq_id=0):
        """accepted counts drafts only. Idle slots leave their history untouched."""
        from .compressor.operator import commit_sources

        self.indexer.upload(control, cq_id=cq_id, accepted=accepted)
        commit_sources(self.candidates, self.indexer.indexer.ctrl, self.histories)
        if self.commit_history is not None:
            self.commit_history(control, accepted)
