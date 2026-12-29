# SPDX-License-Identifier: Apache-2.0
"""Verify 04. The caller owns trace capture, slot descriptors and the RoPE cache."""

import torch

import ttnn

from ...config import verify_rows
from .layout import INDEX_LAYERS
from .norm import supported_input
from .pipeline import pipeline_program

DRAM, L1 = (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
BF, TILE, ROW = (ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)


def _upload(md, x, dtype, memory=DRAM):
    host = ttnn.from_torch(x.contiguous(), dtype=dtype, layout=TILE, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
    return ttnn.to_device(host, md, memory_config=memory)


class Workspace:
    """One set of buffers shared by layers whose consumers finish before reuse."""

    def __init__(self, md, b_max, *, heads_memory=L1, queries_per_page=1, scratch=None):
        if md.dram_grid_size().x * md.dram_grid_size().y != 8:
            raise ValueError("expected Blackhole with eight DRAM banks")
        self.md, self.rows = (md, verify_rows(b_max))

        def allocate(n):
            return _upload(md, torch.zeros(1, 1, self.rows, n, dtype=torch.bfloat16), BF, memory=L1)

        if scratch is None:
            self.qr = allocate(1280)
        else:
            if scratch.md != md or scratch.rows != self.rows:
                raise ValueError("QKV scratch must belong to this mesh and startup capacity")
            self.qr = scratch.qr
        if queries_per_page not in (1, 3):
            raise ValueError("a head tile holds one or three eight-head queries")
        shape = (1, self.rows // queries_per_page, 1 + 8 * queries_per_page, 512)
        self.heads = _upload(md, torch.zeros(shape, dtype=torch.bfloat16), BF, memory=heads_memory)


class QKVPost:
    """Bind a layer's weights. Publish unrotated qr before projecting the main heads."""

    def __init__(self, workspace, layer, gamma_q, gamma_k, wqb):
        self.ws, self.layer = (workspace, layer)
        self.compact_input = layer == 0
        self.gamma, self.kv_gamma = (gamma_q, gamma_k)
        self.weight = wqb

    def _check_activation(self, x):
        if (
            tuple(x.shape) != (1, 1, self.ws.rows, 1792)
            or x.dtype != BF
            or x.layout != TILE
            or (not supported_input(x))
        ):
            raise ValueError("expected BF16 TILE [1,1,6U,1792] from VerifyL0 or AttnFront")

    def _check_input(self, x, ctrl):
        self._check_activation(x)
        if (
            tuple(ctrl.shape) != (self.ws.rows, 32)
            or ctrl.dtype != ttnn.int32
            or ctrl.layout != ROW
            or (ctrl.memory_config() != DRAM)
        ):
            raise ValueError("expected DRAM INT32 control [6U,32]")

    def _pairs(self, states):
        pairs = states[int(self.layer is not None and self.layer >= 2)]["pairs"]
        if (
            tuple(pairs.shape) != (self.ws.rows, 64)
            or pairs.layout != ROW
            or pairs.dtype != BF
            or (pairs.memory_config() != L1)
        ):
            raise ValueError("expected VerifyL0 compact BF16 pairs in interleaved L1")
        return pairs

    def __call__(self, x, ctrl, states, *, draft_cache=None):
        """Produce the local heads and publish qr on index layers."""
        self._check_input(x, ctrl)
        ts, kernels, cbs, sem = pipeline_program(self, x, ctrl, self._pairs(states), draft_cache=draft_cache)
        ttnn.generic_op(ts, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem))
        return (self.ws.heads, self.ws.qr if self.layer in INDEX_LAYERS else None)
