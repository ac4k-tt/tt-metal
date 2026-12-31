# SPDX-License-Identifier: Apache-2.0
"""Reuse Verify's TP8 shared expert in both Prefill chunk sizes."""

from copy import copy

import torch

import ttnn


def complementary_stripes(w0, w1, w2):
    """Keep the same Tile boundaries as the TP8 Gate, Up and Down projections."""
    gate, up, down = w0.chunk(8, dim=-1), w1.chunk(8, dim=-1), w2.chunk(8, dim=-2)
    # Each TP8 rank already owns its own 288 channels. The other columns
    # follow the original order and go through the same BFP8 conversion.
    yield torch.cat([t for c in range(8) for w in (gate, up) for i, t in enumerate(w) if i != c], dim=-1)
    yield torch.cat([t for c in range(8) for i, t in enumerate(down) if i != c], dim=-2)


class ProjectionBuffers:
    """One model-wide set of destinations for the two serial Prefill lanes.

    The next layer may reuse the buffers only after this layer has consumed
    them on the same queue. Do not allocate a gathered output per layer.
    """

    def __init__(self, mesh):
        def allocate(shape):
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )

        self.unpadded = allocate([1, 1, 4096, 1024])
        self.query_rows = allocate([1, 1, 1280, 1280])
        self._project = None
        self._fallback_weight = None
        self.gate_up = allocate([1, 1, 10240, 2304])
        self.down = allocate([1, 1, 2304, 5120])

        self._gather = None

    def project(self, rows, weight):
        # Allocate the link credit before capture, at the first warm-up
        # invocation. Both row counts reuse it on the model's single CQ.
        if self._project is None:
            from ..ops.prefill_output import OutputProjection

            self._project = OutputProjection(rows.device())
        return self._project(rows, weight)

    @property
    def output_b(self):
        # Other fidelity settings retain the public matrix operator.
        if self._fallback_weight is None:
            self._fallback_weight = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 8192, 640]),
                ttnn.bfloat8_b,
                ttnn.TILE_LAYOUT,
                self.unpadded.device(),
                ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._fallback_weight

    def gather(self, weight, dim, destination):
        # Construct the mesh credit under Prefill's collective lifetime
        # tracker, after the resident Verify allocations are complete.
        if self._gather is None:
            from ..ops.prefill_gather import ProjectionGather

            self._gather = ProjectionGather(weight.device())
        return self._gather(weight, dim, destination)


class PrefillSharedExpert:
    """Bind local shared-expert weights with either resident or gathered peer stripes."""

    def __init__(self, mesh, tp, column, w0, w1, w2, *, buffers=None):
        if (
            (tp.dim, tp.inter, tp.ic) != (5120, 2304, 288)
            or tp.w01.dtype != ttnn.bfloat8_b
            or tp.w2.dtype != ttnn.bfloat8_b
        ):
            raise ValueError("Shared Prefill and Verify require BFP8 TP8 shared expert projections")
        self.dim, self.inter = tp.dim, tp.inter
        self.act_a, self.act_b, self.mid_dtype, self.ckc = tp.act_a, tp.act_b, tp.mid_dtype, tp.ckc
        self.w01, self.w2, self.column = tp.w01, tp.w2, column

        self.buffers = buffers
        if buffers is not None:
            return

        def upload(tensor, axis):
            return ttnn.from_torch(
                tensor,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, axis)),
            )

        self.other_w01, self.other_w2 = (
            upload(t, axis) for t, axis in zip(complementary_stripes(w0, w1, w2), (3, 2), strict=True)
        )

    def full_weights(self):
        """Expose whole Gate, Up and Down only for the lifetime of this layer."""
        if self.buffers is None:
            return self
        view = copy(self)
        # Physical order is nine Gate tiles, nine Up tiles per tile row.
        # Transport nine-tile strips so all Gate columns precede all Up
        # columns. Only the restored shape is consumed by the matmul.
        strips = ttnn.experimental.view(self.w01, [1, 1, 2 * self.dim, self.inter // 8])
        full = self.buffers.gather(strips, 3, self.buffers.gate_up)
        view.w01 = ttnn.experimental.view(full, [1, 1, self.dim, 2 * self.inter])
        view.w2 = self.buffers.gather(self.w2, 2, self.buffers.down)
        return view
