# SPDX-License-Identifier: Apache-2.0
"""Bind the physical rows of the Verify graph to the existing EP4 expert state."""

from functools import partial

from .moe_verify_rows import MoEVerifyControl


def check_experts(index, op, routed):
    """Check a real consumer after that graph has bound its model weights."""
    if (
        not op.splitk_down4
        or not op.gate_projs
        or not op.up_projs
        or not op.down_projs
        or any(t is not routed.gu for t in (*op.gate_projs, *op.up_projs))
        or any(t is not routed.down for t in op.down_projs)
    ):
        raise ValueError(f"L{index} prefill and Verify must share both EP4 expert buffers")


class VerifyMoE:
    """The model owns every expert tensor. FFNPost drains the output before the next layer."""

    def __init__(self, model, graph, front, *, prefill):
        import ttnn

        self.front = front
        self.layers = []
        prefill_layers = dict(prefill)
        cached = getattr(model.md, "_dsv41_moe_verify_workspace", None)
        workspace = cached() if cached is not None else None
        if workspace is None or not workspace.is_alive():
            raise ValueError("Verify requires the model's live MoE workspace")
        for index, layer, _ in model.built:
            routed = layer.moe._verify_layer
            shared = layer.shared_tp
            if index != len(self.layers) or routed is None or shared is None:
                raise ValueError("Verify requires contiguous EP4 down4 layers with the TP8 shared expert")
            state = layer.moe.decode.expert_state
            if routed.gu is not state.tt_w0_w1 or routed.down is not state.tt_w2:
                raise ValueError(f"L{index} must use the model's EP4 expert buffers")
            if routed.ws is not workspace:
                raise ValueError(f"L{index} requires the model's shared MoE workspace")
            if routed.routed.gate_up is not routed.gu or routed.routed.down is not routed.down:
                raise ValueError(f"L{index} kernel must use the model's EP4 expert buffers")
            if prefill_layers:
                check_experts(index, prefill_layers[index].umoe, routed)
            self.layers.append((routed, shared))
        if len(self.layers) != len(graph.layers):
            raise ValueError("missing Verify MoE layers")
        self.parallel_shared = None
        if graph.slots == 1:
            from .shared_verify import prepare, supported

            if all(supported(shared) for _, shared in self.layers):
                self.parallel_shared = prepare
        self.control = MoEVerifyControl(model.md, max_num_seqs=graph.max_num_seqs)
        if self.control.capacity.waves == 2:
            from .paired_windows import PairedWindows

            self.control.paired = PairedWindows(workspace)
        self.output = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, graph.rows, 5120]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            model.md,
            ttnn.DRAM_MEMORY_CONFIG,
        )

    def update(self, masks, counts, cq_id):
        self.control.update(masks, counts, cq_id=cq_id)

    def __call__(self, graph, layer):
        return partial(self.forward, layer.index)

    def forward(self, index):
        import ttnn

        if index == 0:
            self.control.prepare()
        routed, shared = self.layers[index]
        h = self.front[index]
        if self.parallel_shared:
            fold = ttnn.allocate_tensor_on_device(
                h.h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, h.h.device(), ttnn.DRAM_MEMORY_CONFIG
            )
        else:
            fold = shared.forward(h.h)
        try:
            program = self.parallel_shared(h.h, shared, fold) if self.parallel_shared else None
            return routed.forward(h.rm, fold=fold, control=self.control, output=self.output, shared_program=program)
        finally:
            ttnn.deallocate(fold)
