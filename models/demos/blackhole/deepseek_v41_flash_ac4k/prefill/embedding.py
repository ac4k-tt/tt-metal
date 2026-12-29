# SPDX-License-Identifier: Apache-2.0
"""Bind the model's input table to the release Prefill column layout."""

import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import ccl
from models.demos.deepseek_v41_flash_d_p.tt.cores import from_torch, max_grid

from ..device_head import ShardedEmbeddingTable


def load_shard(mesh, ck):
    """Build the v0.28.2 TP column shards once for a standalone Prefill server."""
    emb = ck.get("embed.weight")
    if emb.dtype != torch.bfloat16:
        raise ValueError(f"Expected a BF16 vocabulary, got {emb.dtype}")
    return from_torch(
        emb.contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 1)),
    )


def bind_table(mesh, cfg, embedding):
    table = embedding.weight if isinstance(embedding, ShardedEmbeddingTable) else embedding
    if (
        table.device() is not mesh
        or tuple(table.shape) not in ((cfg.vocab_size, cfg.dim), (cfg.vocab_size, cfg.dim // mesh.shape[1]))
        or table.dtype != ttnn.bfloat16
        or table.layout != ttnn.ROW_MAJOR_LAYOUT
        or table.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        raise ValueError(f"Incompatible Prefill embedding: {table.shape} {table.dtype}")
    return table


def lookup_columns(dev_ids, table):
    """Look up the replicated Verify table and select the local TP columns before vision and row exchange."""
    full = ttnn.bringup.embedding(
        dev_ids,
        table,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        max_grid=max_grid(),
    )
    ccl.dealloc(dev_ids)
    shard = ttnn.mesh_partition(full, dim=-1, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ccl.dealloc(full)
    return shard
