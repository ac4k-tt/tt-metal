# SPDX-License-Identifier: Apache-2.0
"""Bind all eight selectors before the model captures the Verify forward trace."""

from dataclasses import dataclass

from ..graph import KV, SELECT


def control_rows(graph, packed):
    """Decode VerifyL0 physical slots for Compressor and Indexer. Inactive payloads may be stale."""
    if len(packed) != 4 * graph.rows or any(len(row) != 32 for row in packed):
        raise ValueError("expected a VerifyL0 [4*T,32] control tensor")
    result = []
    for g in range(4):
        control = packed[g * graph.rows + 1]
        positions = packed[g * graph.rows + 2]
        mask = int(control[2])
        if not 0 <= mask < 1 << graph.slots:
            raise ValueError(f"invalid DP{g} mask")
        slots = []
        offset = 0
        for u in range(graph.slots):
            active = (mask >> u) & 1
            word = int(control[4 + u])
            n = word & 255 if active else 0
            if word >> 8 != offset or (active and n not in (4, 6)):
                raise ValueError(f"invalid DP{g} slot {u} offset or count")
            start = int(positions[8 + 6 * u]) if active else 0
            limit = int(positions[u]) if active else 0
            if limit < 0 or limit > n or start < 0 or start + (limit or n) > 1048576:
                raise ValueError(f"invalid DP{g} slot {u} position or write limit")
            slots.append((active, n, start, limit))
            offset += n
        if int(control[3]) != offset:
            raise ValueError(f"invalid DP{g} live row count")
        for rank in range(8):
            result.append([[active, n, start, rank, 0, limit, 0, 0] for active, n, start, limit in slots])
    return result


@dataclass
class Factory:
    graph: object
    mesh: object
    indexer: object

    def __call__(self, graph, layer):
        if graph != self.graph or layer.index not in SELECT or layer.id_source != layer.index:
            raise ValueError("expected a selecting layer on the bound graph")
        return self.indexer.bound[layer.index]

    def ids_for(self, layer):
        """Attention reads the most recent selection before any later selection overwrites it."""
        if not 0 <= layer < len(self.graph.layers):
            raise ValueError("layer index out of range")
        source = self.graph.layers[layer].id_source
        return None if source is None else self.indexer.bound[source].ids

    def upload(self, packed, *, cq_id, accepted=None):
        """Share slot metadata with Compressor across forward replay and acceptance."""
        import torch
        import ttnn

        h, w = tuple(self.mesh.shape)
        a = self.graph.slots
        x = torch.tensor(control_rows(self.graph, packed), dtype=torch.int32)
        if accepted is not None:
            # An idle slot commits nothing. An active slot commits the seed plus m drafts.
            limits = x[::w, :, 5]
            n = torch.where(limits > 0, limits, x[::w, :, 1])
            if (
                accepted.shape != (h, a)
                or accepted.dtype not in (torch.int32, torch.int64)
                or ((accepted < 0) | (accepted >= n.clamp_min(1))).any()
            ):
                raise ValueError("expected the accepted draft count of every active slot")
            x[:, :, 4] = accepted.repeat_interleave(w, dim=0)
        full = x.reshape(h, w, a, 8).transpose(1, 2).reshape(h * a, w * 8)
        mapper = ttnn.ShardTensor2dMesh(self.mesh, dims=(0, 1), mesh_shape=(h, w))
        host = ttnn.from_torch(full.contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, self.indexer.ctrl, cq_id=cq_id)


def make_factory(graph, mesh, ctrl, keys, inputs, weights):
    """Bind the four logical TP8 groups with queries in physical rows 6*u+j."""
    import ttnn

    if tuple(mesh.shape) != (4, 8):
        raise ValueError("expected a logical DP4 x TP8 mesh")
    if set(keys) != set(KV) or set(inputs) != set(SELECT) or set(weights) != set(SELECT):
        raise ValueError("expected four visible key slabs and all eight selector inputs and weights")
    for source, value in keys.items():
        if value.layout != ttnn.TILE_LAYOUT or value.dtype != ttnn.bfloat8_b:
            raise ValueError(f"L{source} needs a tiled BFP8_B compressor key slab")
        if value.buffer_address() in {v.buffer_address() for l, v in keys.items() if l < source}:
            raise ValueError("different compression sources must keep separate visible history")
    from .indexer import Indexer

    indexer = Indexer(mesh, graph.max_num_seqs, ctrl, keys)
    for layer in SELECT:
        indexer.bind(layer, inputs[layer], weights[layer])
    return Factory(graph, mesh, indexer)


def from_components(graph, mesh, entry, attn_front, qkv_post, compressors, weights):
    """Reuse VerifyL0, AttnFront, QKVPost and Compressor outputs."""
    import torch
    import ttnn

    from .indexer import Inputs

    # L0 regenerates the dynamic fields before every replay. Only the local
    # TP rank is constant, including when the entire group is inactive.
    initial = torch.zeros(4 * graph.slots, 8, 8, dtype=torch.int32)
    initial[:, :, 3] = torch.arange(8)
    ctrl = ttnn.from_torch(
        initial.view(4 * graph.slots, 64),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=tuple(mesh.shape)),
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    pairs = entry.outputs.rope[1]["pairs"]
    keys = {i: compressors[i].history.cache for i in KV}
    inputs = {i: Inputs(attn_front[i].ws.h, qkv_post[i].ws.qr, pairs) for i in SELECT}
    return make_factory(graph, mesh, ctrl, keys, inputs, weights)
