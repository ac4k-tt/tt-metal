# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Store one copy of each routed expert weight tile for prefill and split-K decode."""

import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import torch

import ttnn

BANKS = 8
TILE = 32
HIDDEN = 5120
INTERMEDIATE = 288
KT_PER_BANK = HIDDEN // (BANKS * TILE)
J_TILES = INTERMEDIATE // TILE
GATE_PAGES = BANKS * J_TILES * 2 * KT_PER_BANK
DOWN_PAGES = BANKS * KT_PER_BANK * J_TILES
LOCAL_EXPERTS = 96
MTP_EXPERTS = 32
PAGE_BYTES = 576


def pack_weights(gate, up, down):
    """Reorder intact 32x32 tiles so consecutive pages in each bank are read as a burst.

    The input matrices are one or several expert shards, with a leading expert axis.
    Global tile page IDs vary fastest by bank. TT-Metal interleaves them round-robin.
    """
    if gate.ndim != 3 or gate.shape[1:] != (HIDDEN, INTERMEDIATE) or up.shape != gate.shape:
        raise ValueError("gate and up must each have shape [experts,5120,288]")
    experts = gate.shape[0]
    if not experts or tuple(down.shape) != (experts, INTERMEDIATE, HIDDEN):
        raise ValueError("down must have shape [experts,288,5120]")
    projections = []
    for weights in (gate, up):
        # [expert, bank, k tile, k row, j tile, j column] -> [expert,j,k,bank,row,col]
        tiles = weights.reshape(experts, BANKS, KT_PER_BANK, TILE, J_TILES, TILE)
        projections.append(tiles.permute(0, 4, 2, 1, 3, 5))
    gu = torch.stack(projections, dim=2).reshape(1, 1, experts * GATE_PAGES * TILE, TILE)
    # [expert,k tile,k row,bank,n tile,n column] -> [expert,n,k,bank,row,col]
    dw = down.reshape(experts, J_TILES, TILE, BANKS, KT_PER_BANK, TILE).permute(0, 4, 1, 3, 2, 5)
    return gu, dw.reshape(1, 1, experts * DOWN_PAGES * TILE, TILE)


def enabled(fmt=None, *, num_experts=4 * LOCAL_EXPERTS):
    from ...galaxy_topology import ep4_etp8_enabled

    if not ep4_etp8_enabled():
        return False
    if num_experts == 4 * MTP_EXPERTS:
        # Only the integrated Verify profile owns the two-link H8 workspace.
        required = ("DSV41_AC4K_VERIFY", "DSV41_DRAFT_MOE_TAIL", "DSV41_DRAFT_SHARED_TP")
        if any(os.environ.get(key) != "1" for key in required):
            return False
        if (
            os.environ.get("DSV41_DRAFT_SHARED_DT") == "bf16"
            or os.environ.get("DSV41_DRAFT_STREAM_BF16") == "1"
            or os.environ.get("DSV41_DRAFT_HEAD_BF16") == "1"
        ):
            return False
        attention = os.environ.get("DSV41_DRAFT_ATTN_WDT") or os.environ.get("DSV41_ATTN_WDT", "bfp8")
        if attention != "bfp8" or os.environ.get("DSV41_STREAM_BF16") == "1":
            return False
        # H8 uses the release BFP4 LoFi products with FP32 accumulation.
        if os.environ.get("MOE_COMPUTE_FIDELITY", "LoFi") != "LoFi" or os.environ.get("MOE_COMPUTE_FP32_ACC") == "0":
            return False
        # H8 implements the default clamped activation. A precision probe
        # must retain its original weights and compute kernel as a pair.
        if os.environ.get("MOE_COMPUTE_APPROX") == "0" or os.environ.get("DSV41_DEC_SWIGLU_CLAMP") == "0":
            return False
        if "mtp" not in os.environ.get("DSV41_SWIGLU_CLAMP_SITES", "mtp").split(","):
            return False
    elif num_experts != 4 * LOCAL_EXPERTS:
        return False
    bfp4 = fmt["bfp4"] if fmt else os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", "0") == "0"
    return bool(bfp4)


def selected_layout():
    return "down4"


def compact_dir(cache_dir, layout=None):
    if layout is None:
        layout = selected_layout()
    name = {"v1": "ep4-etp8-bfp4-splitk8-v1", "down4": "ep4-etp8-bfp4-splitk8-down4-v1"}[layout]
    return Path(cache_dir) / name if cache_dir else None


def check_cache_layout(directory, expected):
    # Existing v1 files predate format metadata. The down4 cache has the same
    # physical tensor shapes, so a missing or conflicting marker must not pass.
    marker = directory / "layout.json"
    actual = json.loads(marker.read_text()).get("down_layout") if marker.is_file() else "v1"
    if actual != expected:
        raise ValueError(f"Cache {directory}: expected Down layout {expected}, found {actual}")


def down4_indices(experts=LOCAL_EXPERTS):
    # Interleaved global pages: [expert,output_group5,k9,output_col4,bank8].
    old = torch.arange(experts * DOWN_PAGES, dtype=torch.int64)
    return old.view(experts, 5, 4, 9, 8).transpose(2, 3).reshape(-1)


def _local_shape(pages, experts=LOCAL_EXPERTS):
    return (1, 1, experts * pages * 32, 32)


def ring_page_indices(down, experts=LOCAL_EXPERTS, layout="v1"):
    """Map the compact page sequence to pages of a native host ring shard before DRAM sharding."""
    idx = np.arange(experts * (DOWN_PAGES if down else GATE_PAGES), dtype=np.int64)
    bank = idx % 8
    if down:
        inner = idx // 8 % 9
        n = idx // 72 % 20
        expert = idx // DOWN_PAGES
        chunk = np.maximum(0, inner - 1)
        stored_row = (bank + 8 - chunk) % 8 + (chunk > bank) + (inner == 1)
        source = (((bank * experts + expert) * 5 + n // 4) * 14 + stored_row) * 4 + n % 4
    else:
        k = 20 * bank + idx // 8 % 20
        proj = idx // 160 % 2
        j = idx // 320 % 9
        expert = idx // GATE_PAGES
        stream = np.where(j < 2, k * 4 + 2 * j + proj, 644 + (j - 2) * 336 + k * 2 + proj)
        source = ((stream // 392) * experts + expert) * 392 + stream % 392
    pages = torch.from_numpy(source)
    return pages[down4_indices(experts)] if down and layout == "down4" else pages


def _pages(tensor, coordinate):
    shard = tensor.host_buffer().get_shard(ttnn.MeshCoordinate(coordinate))
    if shard is None:
        raise ValueError(f"EP4 host weight shard missing at {coordinate}")
    return torch.from_dlpack(shard).view(-1, PAGE_BYTES)


def repack_ring_tensor(source, mesh, down, layout="v1", *, experts=LOCAL_EXPERTS):
    if source.dtype != ttnn.bfloat4_b or source.layout != ttnn.TILE_LAYOUT:
        raise ValueError("split-K requires BFLOAT4_B ring data")
    shape = (8, 1, experts, 5, 448, 128) if down else (8, 1, experts, 14, 224, 128)
    if tuple(source.shape) != shape:
        raise ValueError(f"unexpected EP4 ring shard shape {tuple(source.shape)}, expected {shape}")
    pages = DOWN_PAGES if down else GATE_PAGES
    return _copy_pages(source, mesh, pages, ring_page_indices(down, experts, layout=layout))


def _copy_pages(source, mesh, pages, indices):
    shape = _local_shape(pages, len(indices) // pages)
    dest = ttnn.allocate_tensor_on_host(ttnn.Shape(shape), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh)
    for coord in product(range(4), range(8)):
        torch.index_select(_pages(source, coord), 0, indices, out=_pages(dest, coord))
    # allocate_tensor_on_host creates an empty TensorTopology. An unlabelled
    # tensor is serialized as a single replicated shard. Retain its buffers
    # and explicitly mark each rank's payload as independently distributed.
    return ttnn.from_host_shards(ttnn.get_device_tensors(dest), ttnn.MeshShape(4, 8))


def _checkpoint(weights, experts):
    gates, downs = [], []
    for group, tp in product(range(4), range(8)):
        e = slice(experts * group, experts * (group + 1))
        n = slice(288 * tp, 288 * (tp + 1))
        gu, dw = pack_weights(weights["w0"][0, e, :, n], weights["w1"][0, e, :, n], weights["w2"][0, e, n, :])
        for shards, packed in ((gates, gu), (downs, dw)):
            bf16 = ttnn.from_torch(packed, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            shards.append(ttnn.to_dtype(bf16, ttnn.bfloat4_b))
    return tuple(ttnn.from_host_shards(shards, ttnn.MeshShape(4, 8)) for shards in (gates, downs))


def _validate_table(tensor, pages, experts):
    if (
        tuple(tensor.shape) != _local_shape(pages, experts)
        or tensor.dtype != ttnn.bfloat4_b
        or tensor.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"invalid compact weight table, expected BFLOAT4_B {_local_shape(pages, experts)}")
    if len(ttnn.get_device_tensors(tensor)) != 32:
        raise ValueError("compact weights must contain 32 distinct EP4 x ETP8 rank shards")


def load(mesh, weights, *, experts=LOCAL_EXPERTS):
    from models.common.moe.tt_moe_decode import _expert_weight_dtype

    from .ep4_weights import _CACHE_FILES, RoutedExpertWeights, _cache_complete, _cache_path, _Geometry, _save_cache

    if tuple(mesh.shape) != (4, 8) or _expert_weight_dtype() != ttnn.bfloat4_b:
        raise ValueError(
            "EP4 x ETP8 compact Down4 weights require an EP4 x ETP8 logical mesh and BFLOAT4_B routed experts"
        )
    cache = weights.get("cache_dir")
    layout = selected_layout()
    compact, v1, ring = compact_dir(cache, layout), compact_dir(cache, "v1"), _cache_path(cache)
    sources = [(compact, layout)]
    if layout == "down4":
        sources.append((v1, "v1"))
    sources.append((ring, "ring"))
    source, source_layout = next(((path, kind) for path, kind in sources if _cache_complete(path)), (None, None))
    if source is not None and source_layout != "ring":
        check_cache_layout(source, source_layout)
    if source is None:
        geometry = _Geometry.from_weights(weights.get("w0"), weights.get("w1"), weights.get("w2"))
    else:
        geometry = _Geometry(**json.loads((source / _CACHE_FILES[2]).read_text()))
    if experts not in (MTP_EXPERTS, LOCAL_EXPERTS) or geometry != _Geometry(1, experts, 5120, 288):
        raise ValueError(f"split-K requires one layer with {experts} local 5120×288 experts, got {geometry}")

    if source is not None and source == compact:
        gu, dw = (ttnn.load_tensor(str(compact / name)) for name in _CACHE_FILES[:2])
    elif source_layout == "v1":
        gu = ttnn.load_tensor(str(source / _CACHE_FILES[0]))
        original = ttnn.load_tensor(str(source / _CACHE_FILES[1]))
        _validate_table(original, DOWN_PAGES, experts)
        dw = _copy_pages(original, mesh, DOWN_PAGES, down4_indices(experts))
        del original
    elif source is not None:
        # Load and release each original host tensor separately. Its encoded 576-byte
        # pages are copied verbatim; no floating-point conversion or device ring allocation.
        gu = repack_ring_tensor(ttnn.load_tensor(str(ring / _CACHE_FILES[0])), mesh, down=False, experts=experts)
        dw = repack_ring_tensor(
            ttnn.load_tensor(str(ring / _CACHE_FILES[1])), mesh, down=True, layout=layout, experts=experts
        )
    else:
        gu, dw = _checkpoint(weights, experts)
        if layout == "down4":
            dw = _copy_pages(dw, mesh, DOWN_PAGES, down4_indices(experts))

    for tensor, pages in ((gu, GATE_PAGES), (dw, DOWN_PAGES)):
        _validate_table(tensor, pages, experts)
    if compact is not None and source != compact:
        shared_gate = source / _CACHE_FILES[0] if source_layout == "v1" else None
        _save_cache(compact, geometry, gu, dw, down_layout=layout, shared_gate=shared_gate)
    return RoutedExpertWeights(
        ttnn.to_device(gu, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        ttnn.to_device(dw, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        experts,
        5120,
        288,
        splitk_layout=layout,
    )
