# SPDX-License-Identifier: Apache-2.0
"""Parallel 12-row routers share one EP4 dispatch and one H8 pass over the local expert union."""

from copy import copy
import ttnn

from .moe_return import source_slot_memory_config
from .moe_partial import build_joined_return_tail
from .moe_verify_rows import bind_window


class PairedWindows:
    """Persistent B16 scratch. No weights, K decisions or request-local state."""

    def __init__(self, workspace):
        def like(t):
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(t.shape)), t.dtype, t.layout, workspace.mesh, t.memory_config()
            )

        routed = workspace.routed
        self.upper = tuple(like(t) for t in routed.buffers.tt_dispatch_output_tensors)
        self.records = like(routed.records)
        self.sources = ttnn.allocate_tensor_on_device(
            ttnn.Shape([6, 24, 5120]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            workspace.mesh,
            source_slot_memory_config(72, 24),
        )
        self.h8 = routed.h8
        if self.h8.rows != 96:
            raise ValueError("B16 requires a single 96-row expert workspace at model load")
        self.collective = copy(workspace.etp.collective)
        self.collective.full_tile = True

    def run(self, ws, routed, x, shared, control, view):
        from .moe_verify import compose

        window = (control, 0)
        sparse, ids = ws.front.dispatch(routed, x, window=window, upper=(*self.upper, self.records))
        h = self.h8
        experts = h.build_streamed_experts(
            routed.gate_up, routed.down, routed.expert_progress, dispatch=(sparse, ids, routed.axis, self.upper[:2])
        )
        upstream = build_joined_return_tail(
            h.slots,
            h.return_plan,
            self.sources,
            routed.records,
            shared,
            ws.partial,
            workspace=routed.return_workspace,
            experts=experts,
            source_rows=24,
            progress=routed.expert_progress,
            upper_records=self.records,
        )
        joined = compose(routed.mesh, upstream, ws.partial, view, self.collective, ws.producers, planes=control)
        ttnn.generic_op(*bind_window(*joined, window))
