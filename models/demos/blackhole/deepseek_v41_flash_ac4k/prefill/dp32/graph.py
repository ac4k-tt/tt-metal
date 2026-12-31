# SPDX-License-Identifier: Apache-2.0
"""A DP32 forward graph borrows the model's resident weights and prefix state."""

import torch

import ttnn

from ...ops.moe.ep32.routing import STRIPE
from ...upstream.flash_d_p.tt.common import DRAM
from ...upstream.flash_d_p.tt.cores import max_grid
from .block import Block
from .cache import Batch
from .queries import QueryWindow, positions, stripe_lengths
from .tensors import distinct, replica


class Dp32Graph:
    def __init__(self, model):
        self.mesh, self.cfg = model.mesh, model.cfg
        self.weights = model.weights
        self.history = model.state
        self.workspace = model.workspace
        self.angles, self.ranks = self.workspace.angles, self.workspace.ranks
        self.layers = [
            Block(self.cfg, i, layer, model.down_return, hot_expert_assist=model.hot_expert_assist)
            for i, layer in self.weights.layers.items()
        ]
        self.final_source = max([*self.cfg.kv_sources, *self.cfg.engram_layers])
        self.constants = {}
        self.shared_counts = {}
        self._trace = None

    def close(self):
        self.release_trace()
        self.constants.clear()
        self.shared_counts.clear()
        self.layers.clear()
        self.weights = self.history = self.workspace = self.ranks = self.angles = None

    def _counts(self, rows):
        if rows not in self.shared_counts:
            table = torch.full((1, 16), rows // 32, dtype=torch.int32)
            self.shared_counts[rows] = replica(self.mesh, table, ttnn.uint32, False)
        return self.shared_counts[rows]

    def _constants(self, rows):
        if rows not in self.constants:
            pre = torch.zeros(1, 1, rows, 24)
            pre[..., 0] = 1
            self.constants[rows] = replica(self.mesh, pre, ttnn.float32), self._counts(rows)
        return self.constants[rows]

    def prepare(self, tokens, lengths=None, *, target=None):
        if tokens.ndim != 2 or tokens.shape[0] != 32 or not tokens.shape[1] or tokens.shape[1] % 128:
            raise ValueError("Expected a token matrix with 32 data-parallel rows, padded to 128")
        rows = tokens.shape[1]
        if lengths is None:
            lengths = torch.full((32,), rows, dtype=torch.int32)
        else:
            lengths = torch.as_tensor(lengths, dtype=torch.int32)
        if tuple(lengths.shape) != (32,) or not bool(((lengths >= 0) & (lengths <= rows)).all()):
            raise ValueError("Expected one valid length per rank")
        live = torch.arange(rows)[None, :] < lengths[:, None]
        tokens = torch.where(live, tokens.long(), torch.zeros((), dtype=torch.long))
        if not bool(((tokens >= 0) & (tokens < self.cfg.vocab_size)).all()):
            raise ValueError("Token outside the vocabulary")
        input_ids, counts, last_row, tables = target or (None, None, None, {})
        ids = distinct(self.mesh, tokens.int()[:, None, :], ttnn.uint32, target=input_ids)

        def control(index):
            return distinct(
                self.mesh,
                stripe_lengths(lengths, index),
                ttnn.uint32,
                target=None if counts is None else counts[index],
            )

        valid = [control(i) for i in range(rows // STRIPE)]
        last = distinct(self.mesh, positions(lengths, len(self.layers)), ttnn.uint32, target=last_row)
        engrams = {
            i: block.engram.gather(tokens, self.history.tail, tables.get(i))
            for i, block in enumerate(self.layers)
            if block.engram is not None
        }
        return ids, valid, last, engrams

    def forward(self, inputs, batch, final):
        ids, valid, last, engrams = inputs
        pre, shared = self._constants(batch.rows)
        for angles in self.angles.values():
            angles.bind(batch.start, batch.rows)
        e = ttnn.bringup.embedding(
            ids,
            self.weights.embedding,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
            max_grid=max_grid(),
        )
        e = ttnn.reshape(e, [1, 1, batch.rows, 5120])
        h = ttnn.concat([e] * 4, dim=-1, memory_config=DRAM)
        for i, block in enumerate(self.layers):
            batch.query = None
            controls = self.ranks, shared, valid
            width = (len(self.layers) - i) * STRIPE
            if final and i >= self.final_source and width < batch.rows:
                batch.query = QueryWindow(width, last)
                controls = self.ranks, self._counts(width), batch.query.stripes(valid)
            h, pre = block(h, pre, batch, controls, engrams.get(i))
        return self.weights.head.last(h, pre, last) if final else None

    def capture(self, tokens, lengths=None):
        """Warm and record one whole suffix graph. The prefix and input width stay fixed until release."""
        self.release_trace()
        rows = tokens.shape[1]
        inputs = self.prepare(tokens, lengths)

        def run():
            return self.forward(inputs, Batch(self.history, self.history.tip, rows), True)

        run()
        ttnn.synchronize_device(self.mesh)
        handle = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            try:
                out = run()
            finally:
                ttnn.end_trace_capture(self.mesh, handle, cq_id=0)
            ttnn.synchronize_device(self.mesh)
        except BaseException:
            ttnn.release_trace(self.mesh, handle)
            raise
        self._trace = (handle, rows, inputs, out)
        return handle

    def release_trace(self):
        """Retire the graph before moving its prefix, changing shape, or closing the mesh."""
        if self._trace is not None:
            handle = self._trace[0]
            ttnn.synchronize_device(self.mesh)
            ttnn.release_trace(self.mesh, handle)
            self._trace = None

    def complete(self, tokens, lengths=None):
        """Return first-token logits without committing suffix writes.

        Captured output is a model-owned buffer valid until the next replay.
        """
        if self._trace is not None:
            handle, rows, inputs, out = self._trace
            if tokens.shape[1] == rows:
                self.prepare(tokens, lengths, target=inputs)
                ttnn.execute_trace(self.mesh, handle, cq_id=0, blocking=False)
                return out
            self.release_trace()
        batch = Batch(self.history, self.history.tip, tokens.shape[1])
        return self.forward(self.prepare(tokens, lengths), batch, True)
