# SPDX-License-Identifier: Apache-2.0
"""P-only MoE on the four two-row TP8 groups, using the resident EP4 expert shards."""

import copy

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_layer import shared_big
from models.demos.deepseek_v41_flash_d_p.tt import ccl, chunk_scalars, vision_p
from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM, cast
from models.demos.deepseek_v41_flash_d_p.tt.cores import sub_cores

from ..ops.moe import prefill_mesh
from ..ops.tp8 import tp8_all_gather
from .shared import PrefillSharedExpert
from .unified_moe import DSV41UnifiedMoE, moe_cols


def _gather_rows(x):
    return tp8_all_gather(x, dim=2, cluster_axis=1)


class Ac4kPrefillMoE:
    """Consume and return the contiguous S/32 rows owned by this chip.

    The two rows of each TP8 group own one quarter of the experts.
    With resident Down4 weights, broadcast the input and Top-6 metadata
    on the 8-by-4 torus and return weighted partials to the token owner.
    The replicated shared expert is added once, on that owner.
    """

    ep4 = True
    # The unified path for other weight layouts uses four two-row grids.
    expert_groups = 4
    dp4 = False

    def __init__(self, mesh, cfg, layer, chunk, own_rows, shared):
        if tuple(mesh.shape) != (4, 8) or not own_rows or int(cfg.dim) != 5120:
            raise ValueError("EP4 P-only requires SP4 x TP8 with OWN_ROWS and hidden size 5120")
        if int(layer) != shared["layer"] or shared["mesh"] is not mesh:
            raise ValueError(f"EP4 expert shards do not match the mesh and layer {layer}")
        self.gate = shared["gate"]
        self.shared = shared["shared"]
        self.mc = shared["mesh_config"]
        self.cc = shared["ccl"]
        self.routed = DSV41UnifiedMoE(
            mesh, int(layer), ring=shared["ring"], gate=self.gate, ep4=True, expert_groups=self.expert_groups
        )
        self.fold = ccl.glue_fold()
        self._set_chunk(chunk)

    def _set_chunk(self, chunk):
        if chunk not in (1024, 5120):
            raise ValueError(f"EP4 P-only needs a 1024 or 5120 token chunk, got {chunk}")
        self.chunk = chunk
        self.rows = chunk // 32

    def at_chunk(self, chunk):
        # The sibling lane has its own shape and shares all resident tensors.
        sibling = copy.copy(self)
        sibling._set_chunk(chunk)
        return sibling

    def _unified(self, h, vl):
        routed = moe_cols(
            self.routed,
            self.gate,
            h,
            self.mc,
            self.cc,
            vl=vl,
            gather_rows=_gather_rows,
        )
        return routed, shared_big(self.shared, h)

    def _branches(self, h, vl):
        if self.routed.splitk_down4 and self.routed.lut is None:
            shared = self.shared.full_weights() if isinstance(self.shared, PrefillSharedExpert) else self.shared
            if self.dp4:
                # Every short request starts on the first eight logical
                # ranks in the equivalent SP run. Keep that addition order.
                return prefill_mesh.project(self.routed, self.gate, h, vl, shared, fixed_origin=True)
            # SP32 rows are contiguous in natural order even after an
            # off-grid resume. Only a padded trace needs the live length.
            cs = chunk_scalars.instance(self.routed.md)
            limits = None
            if cs is not None and cs.ctx is not None and cs.ctx["chunk"] == self.chunk:
                if cs.ctx["end"] - cs.ctx["start"] < self.chunk:
                    limits = (cs.table, chunk_scalars.P_WORDS["partial_len"])
            return prefill_mesh.project(self.routed, self.gate, h, vl, shared, limits=limits)
        return self._unified(h, vl)

    def __call__(self, x, xq_ready=False, fed=False):
        if xq_ready or fed or x.layout != ttnn.TILE_LAYOUT or tuple(x.shape) != (1, 1, self.rows, 5120):
            raise ValueError("EP4 P-only expects unfed normalized TILE rows in SP, TP, token order")
        h = cast(x, ttnn.bfloat16)
        routed, shared = self._branches(h, None if self.dp4 else vision_p.router_vl(self.rows))
        if h is not x:
            ccl.dealloc(h)
        # Use the existing EP4 prefill FP32 addition, then P's BF16 MoE boundary.
        routed32 = cast(routed, ttnn.float32)
        if routed32 is not routed:
            ccl.dealloc(routed)
        y = ttnn.add(routed32, shared, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(shared))
        ccl.dealloc(routed32)
        ccl.dealloc(shared)
        if self.fold:
            return y
        y32 = cast(y, ttnn.float32)
        ccl.dealloc(y)
        return y32
