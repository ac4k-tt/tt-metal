# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pack one copy of each layer's routed weights for EP4 across the TP8 groups."""

import json
import os
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from ttnn.experimental import moe_compute_utils

import ttnn
from models.common.moe.tt_moe_decode import _expert_weight_dtype

EP_GROUPS = 4
EXPERT_TP_SIZE = 8
_CACHE_FILES = ("w0_w1.tensorbin", "w2.tensorbin", "geometry.json")


@dataclass(frozen=True)
class RoutedExpertWeights:
    tt_w0_w1: ttnn.Tensor
    tt_w2: ttnn.Tensor
    experts_per_group: int
    hidden_size: int
    intermediate_size: int
    splitk_layout: str | None = None


@dataclass(frozen=True)
class _Geometry:
    layers: int
    experts_per_group: int
    hidden_size: int
    intermediate_size: int

    @classmethod
    def from_weights(cls, w0, w1, w2):
        if w0 is None or w1 is None or w2 is None:
            raise ValueError("EP4 weight cache miss requires checkpoint weights")
        layers, experts, hidden_size, intermediate_size = w0.shape
        if tuple(w1.shape) != tuple(w0.shape) or tuple(w2.shape) != (layers, experts, intermediate_size, hidden_size):
            raise ValueError("EP4 gate, up and down weights have incompatible shapes")
        if experts % EP_GROUPS or intermediate_size % (EXPERT_TP_SIZE * ttnn.TILE_SIZE):
            raise ValueError(
                "EP4 expert count and ETP8 intermediate channels must divide evenly into tile-aligned shards"
            )
        return cls(layers, experts // EP_GROUPS, hidden_size, intermediate_size // EXPERT_TP_SIZE)


def _cache_path(cache_dir, fmt=None):
    bfp4 = fmt["bfp4"] if fmt else _expert_weight_dtype() == ttnn.bfloat4_b
    precision = "bfp4" if bfp4 else "bfp8"
    return Path(cache_dir) / f"ep4-etp8-{precision}-ring8-v1" if cache_dir else None


def _cache_complete(directory):
    return directory is not None and all((directory / name).is_file() for name in _CACHE_FILES)


def ep4_cache_is_warm(cache_dir, fmt=None, *, num_experts=384):
    """The model's EP32 tensorbins cannot be used for sliced experts."""
    from . import ep4_splitk_weights

    if ep4_splitk_weights.enabled(fmt, num_experts=num_experts):
        layout = ep4_splitk_weights.selected_layout()
        if _cache_complete(ep4_splitk_weights.compact_dir(cache_dir, layout)):
            return True
        if layout == "down4" and _cache_complete(ep4_splitk_weights.compact_dir(cache_dir, "v1")):
            return True
    return _cache_complete(_cache_path(cache_dir, fmt))


def _pack_host_shards(tensors, *, channel_dim, geometry, pack):
    """Pack the expert interval for each logical row and its channel interval for each column."""
    shards = []
    weight_dtype = _expert_weight_dtype()
    for group, tp_rank in product(range(EP_GROUPS), range(EXPERT_TP_SIZE)):
        local_tensors = [
            tensor.narrow(1, group * geometry.experts_per_group, geometry.experts_per_group)
            .narrow(channel_dim, tp_rank * geometry.intermediate_size, geometry.intermediate_size)
            .contiguous()
            for tensor in tensors
        ]
        packed = pack(*local_tensors)
        # The stock path also quantizes tiled BF16 on host. Packing here keeps the
        # raw weights and packing temporaries off device while the KV pool is live.
        bf16 = ttnn.from_torch(packed, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        shards.append(ttnn.to_dtype(bf16, weight_dtype))
        del local_tensors, packed, bf16
    return ttnn.from_host_shards(shards, ttnn.MeshShape(EP_GROUPS, EXPERT_TP_SIZE))


def _pack_checkpoint_weights(weights, geometry, shard_maps):
    w0_w1_shards = shard_maps.w0_w1_shard_map
    up = _pack_host_shards(
        (weights["w0"], weights["w1"]),
        channel_dim=3,
        geometry=geometry,
        pack=lambda w0, w1: moe_compute_utils.prepare_w0_w1_tensor_for_moe_compute(
            w0,
            w1,
            geometry.layers,
            geometry.experts_per_group,
            geometry.hidden_size,
            geometry.intermediate_size,
            w0_w1_shards,
        ),
    )
    down = _pack_host_shards(
        (weights["w2"],),
        channel_dim=2,
        geometry=geometry,
        pack=lambda w2: moe_compute_utils.prepare_w2_tensor_for_moe_compute(
            w2,
            geometry.layers,
            geometry.experts_per_group,
            geometry.intermediate_size,
            geometry.hidden_size,
            shard_maps.w2_shard_map,
            w0_w1_shards,
        ),
    )
    return up, down


def _fsync_path(path):
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) if path.is_dir() else os.O_RDONLY
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_cache(directory, geometry, up, down, *, down_layout=None, shared_gate=None):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging_dir:
        staging = Path(staging_dir)
        if shared_gate is None:
            ttnn.dump_tensor(str(staging / _CACHE_FILES[0]), up)
            _fsync_path(staging / _CACHE_FILES[0])
        else:
            (staging / _CACHE_FILES[0]).symlink_to(os.path.relpath(shared_gate, directory))
        ttnn.dump_tensor(str(staging / _CACHE_FILES[1]), down)
        _fsync_path(staging / _CACHE_FILES[1])
        staged_names = [_CACHE_FILES[0], _CACHE_FILES[1]]
        if down_layout == "down4":
            (staging / "layout.json").write_text(json.dumps({"down_layout": down_layout}))
            _fsync_path(staging / "layout.json")
            staged_names.append("layout.json")
        (staging / _CACHE_FILES[2]).write_text(json.dumps(asdict(geometry)))
        _fsync_path(staging / _CACHE_FILES[2])
        staged_names.append(_CACHE_FILES[2])
        # The geometry file is published last as the completion marker for the weight files.
        for name in staged_names:
            (staging / name).replace(directory / name)
        _fsync_path(directory)


def build_ep4_weights(mesh_device, weights, *, num_experts=None):
    """Share the configured routed-weight format between prefill and decode."""
    from . import ep4_splitk_weights

    if num_experts is None:
        w0 = weights.get("w0")
        num_experts = int(w0.shape[1]) if w0 is not None else 384
    if ep4_splitk_weights.enabled(weights.get("fmt"), num_experts=num_experts):
        return ep4_splitk_weights.load(mesh_device, weights, experts=num_experts // EP_GROUPS)
    if tuple(mesh_device.shape) != (EP_GROUPS, EXPERT_TP_SIZE):
        raise ValueError(f"EP4 x ETP8 needs a logical (4, 8) mesh, got {mesh_device.shape}")
    cache_dir = weights.get("cache_dir")
    directory = _cache_path(cache_dir, weights.get("fmt"))
    cache_hit = _cache_complete(directory)
    if cache_hit:
        geometry = _Geometry(**json.loads((directory / _CACHE_FILES[2]).read_text()))
    else:
        geometry = _Geometry.from_weights(weights.get("w0"), weights.get("w1"), weights.get("w2"))
    shard_maps = ttnn.experimental.get_weight_core_shard_maps(
        mesh_device, geometry.hidden_size, geometry.intermediate_size
    )
    if len(shard_maps.w0_w1_shard_map) != 8 or shard_maps.dram_core_range_set.num_cores() != 8:
        raise ValueError("EP4 x ETP8 requires an eight-core local matmul ring and eight DRAM banks")
    if cache_hit:
        up = ttnn.load_tensor(str(directory / _CACHE_FILES[0]))
        down = ttnn.load_tensor(str(directory / _CACHE_FILES[1]))
    else:
        up, down = _pack_checkpoint_weights(weights, geometry, shard_maps)
        if directory is not None:
            _save_cache(directory, geometry, up, down)
    memory = ttnn.experimental.get_weight_mem_configs(
        mesh_device,
        num_layers=geometry.layers,
        experts_per_device=geometry.experts_per_group,
        hidden_size=geometry.hidden_size,
        intermediate_size=geometry.intermediate_size,
        has_bias=False,
    )
    return RoutedExpertWeights(
        ttnn.to_device(up, mesh_device, memory_config=memory.w0_w1),
        ttnn.to_device(down, mesh_device, memory_config=memory.w2),
        geometry.experts_per_group,
        geometry.hidden_size,
        geometry.intermediate_size,
    )
