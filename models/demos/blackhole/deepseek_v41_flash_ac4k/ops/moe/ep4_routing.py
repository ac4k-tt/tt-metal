# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Route an expert's eight weight shards along the eight corresponding mesh columns."""

from dataclasses import dataclass
from types import SimpleNamespace
from weakref import WeakValueDictionary


@dataclass
class _ExpertMapping:
    """Weak-referenceable owner for a TTNN tensor, which itself keeps the mesh alive."""

    tensor: object


def decode_destinations(num_experts, mesh_shape):
    """Return the [source device, expert] table in the decode CCL's logical mesh numbering."""
    groups, shards = mesh_shape
    experts_per_group = num_experts // groups
    return [
        [(expert // experts_per_group) * shards + tp for expert in range(num_experts)]
        for _ in range(groups)
        for tp in range(shards)
    ]


def build_ep4_expert_state(mesh_device, weights, num_experts):
    import torch

    import ttnn

    from .ep4_weights import build_ep4_weights

    packed = build_ep4_weights(mesh_device, weights, num_experts=num_experts)
    mappings = getattr(mesh_device, "_dsv41_ep4_expert_mappings", None)
    if mappings is None:
        mappings = mesh_device._dsv41_ep4_expert_mappings = WeakValueDictionary()
    mapping = mappings.get(num_experts)
    if mapping is None:
        table = torch.tensor(decode_destinations(num_experts, tuple(mesh_device.shape)), dtype=torch.int32)
        tensor = ttnn.from_torch(
            table,
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.uint16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        mapping = mappings[num_experts] = _ExpertMapping(tensor)
    # Live expert states share the mapping. The mesh must not own its own device tensor.
    state = SimpleNamespace(
        tt_w0_w1=packed.tt_w0_w1,
        tt_w2=packed.tt_w2,
        tt_expert_mapping=mapping.tensor,
        _mapping_owner=mapping,
    )
    if packed.splitk_layout is not None:
        checkpoint_layer = weights.get("layer_id", 0)

        def splitk_weights(layer_id):
            if layer_id not in (0, checkpoint_layer):
                raise ValueError(f"requested layer {layer_id} from checkpoint layer {checkpoint_layer}")
            if packed.splitk_layout == "down4":
                return packed.tt_w0_w1, packed.tt_w2, "down4"
            return packed.tt_w0_w1, packed.tt_w2

        state.splitk_weights = splitk_weights
    return state
