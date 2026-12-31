# SPDX-License-Identifier: Apache-2.0
"""EP32 routed and shared experts consume model-owned tensors."""

import ttnn

from ...ops.moe.ep32 import panels, return_path, routing
from ...ops.moe.ep32.projection import project
from ...upstream.flash_d_p.tt.common import DRAM
from .tensors import rows_of


class ExpertLayer:
    def __init__(self, weights, down_return=None, *, hot_expert_assist=False):
        self.router, self.routed, self.shared = weights.router, weights.routed, weights.shared
        self.cutoff, self.scale = weights.cutoff, weights.scale
        self.layout = weights.layout
        self.down_return = down_return
        if hot_expert_assist and (down_return is not None or self.routed[0].shape[1] != routing.LOCAL):
            raise ValueError("hot_expert_assist requires the native layout and separate return")
        self.hot_expert_assist = hot_expert_assist

    def shared_out(self, h, table):
        act = project(h, table, self.shared[0], False, shared=True)
        return project(act, table, self.shared[1], True, shared=True)

    def routed_out(self, h, ranks, active, staged=None):
        strips = []
        for i, live in enumerate(active):
            stripe = rows_of(h, i * routing.STRIPE, routing.STRIPE)
            ids, scores = routing.top6(stripe, *self.router, self.cutoff, self.scale)
            strips.append(self.layout.records(ids, scores, live))
        meta = strips[0] if len(strips) == 1 else ttnn.concat(strips, dim=2, memory_config=DRAM)
        if self.down_return is not None:
            return routing.fused_exchange(h, meta, ranks, self.routed, self.down_return)
        if staged is not None:
            return routing.exchange(h, meta, ranks, self.routed, staged=staged)
        return routing.exchange(h, meta, ranks, self.routed)

    def __call__(self, h, ranks, counts, valid):
        shared = self.shared_out(h, counts)
        # One shared temporary set per layer, never a copy per graph.
        use_panels = (
            self.hot_expert_assist
            and len(valid) >= 8
            and self.routed[0].dtype == ttnn.uint8
            and return_path.supported()
        )
        staged = panels.LayerPanels() if use_panels else None
        parts = []
        for start in range(0, len(valid), routing.GROUP):
            active = valid[start : start + routing.GROUP]
            rows = rows_of(h, start * routing.STRIPE, len(active) * routing.STRIPE)
            parts.append(self.routed_out(rows, ranks, active, staged))
        routed = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2, memory_config=DRAM)
        return ttnn.add(ttnn.typecast(routed, ttnn.float32), shared, dtype=ttnn.bfloat16, memory_config=DRAM)
