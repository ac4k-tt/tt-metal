# SPDX-License-Identifier: Apache-2.0
"""P-only EP4 weight source for the v0.28.2 P model's weight_source.experts interface."""

import json

import ttnn

from models.demos.blackhole.deepseek_v41_flash.tt import layer_fmt
from models.demos.blackhole.deepseek_v41_flash.tt.router import DSV41Gate
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_v2 import DSV41SharedExpertV2

from .. import loader
from ..config import profile
from ..galaxy_topology import ac4k_prefill_enabled
from ..moe_block import CONFIG_PATH, DSV41MoEBlock
from ..moe_weights import NUM_ROUTED, load_router_weights, prefill_gate
from ..ops.moe import ep4_weights


class Ac4kPrefillWeights:
    """Keep a single copy of each P layer without constructing Decode or Verify.

    A colocated server reads its resident layer weights instead. A
    standalone P runtime can install this source for experts, or attach it
    to its paged state as prefill_experts when also using the rel7 dense
    and RoPE providers.
    """

    def __init__(self, mesh, mesh_config, ccl, *, users_per_group):
        if not ac4k_prefill_enabled() or tuple(mesh.shape) != (4, 8) or users_per_group not in (1, 2, 4):
            raise ValueError("Standalone EP4 P requires an SP4 x TP8 mesh with B4, B8 or B16")
        self.mesh = mesh
        self.mesh_config = mesh_config
        self.ccl = ccl
        self._gate_cfg = DSV41MoEBlock._configs(mesh, users_per_group, ttnn.Topology.Linear, False)[1]
        self._cutoffs = json.loads((CONFIG_PATH.parent / "gate_cutoffs.json").read_text())
        self._layers = {}

    def experts(self, layer):
        layer = int(layer)
        if str(layer) not in self._cutoffs:
            raise KeyError(f"No P-only expert weights for layer {layer}")
        if layer not in self._layers:
            self._layers[layer] = self._load(layer)
        return self._layers[layer]

    def _load(self, layer):
        weights = loader.load_moe_layer(layer)
        if weights.get("expert_mapping") is not None:
            raise ValueError("EP4 P-only requires contiguous routed expert placement")
        with layer_fmt.env_ctx(weights.get("fmt")):
            packed = ep4_weights.build_ep4_weights(self.mesh, weights, num_experts=NUM_ROUTED)
            cutoff = self._cutoffs[str(layer)]
            if profile().adaptive_prefill and packed.splitk_layout == "down4":
                gate = prefill_gate(self.mesh, self._gate_cfg, weights, cutoff, load_router_weights(self.mesh, weights))
            else:
                gate = DSV41Gate(
                    self.mesh,
                    self._gate_cfg,
                    torch_gate_weight=weights["gate_weight"],
                    torch_gate_bias=weights["gate_bias"],
                    bias_shift=cutoff,
                    torch_gate_bias_vl=weights.get("gate_bias_vl"),
                )
        ring = (packed.tt_w0_w1, packed.tt_w2)
        if packed.splitk_layout == "down4":
            ring += ("down4",)
        shared = DSV41SharedExpertV2(
            self.mesh, *(weights[name][NUM_ROUTED] for name in ("shared_w0", "shared_w1", "shared_w2"))
        )
        return dict(
            layout="ep4_etp8",
            layer=layer,
            mesh=self.mesh,
            ring=ring,
            gate=gate,
            shared=shared,
            mesh_config=self.mesh_config,
            ccl=self.ccl,
        )
