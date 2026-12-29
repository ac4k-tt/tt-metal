# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import device_head as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.device_head import DIM, HC, _cache, embed_rm_on, embed_shard_on


class ShardedEmbeddingTable(_tt.ShardedEmbeddingTable):
    def __init__(self, mesh_device, embed_weight=None):
        rows, cols = tuple(mesh_device.shape)
        assert DIM % (cols * 32) == 0
        self.md, self.cols = mesh_device, cols
        self.topology = ttnn.Topology.Linear
        self.weight = ttnn.as_tensor(
            embed_weight.to(torch.bfloat16) if embed_weight is not None else None,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 1), mesh_shape=(rows, cols)),
            cache_file_name=_cache(f"embed_bf16_rm_dshard{cols}"),
        )

    def _ag(self, x):
        """all_gather of a 4D tensor over the mesh columns along dim 3 (model CCL when set_ccl was called, else the sync op)."""
        mc = getattr(self, "mc", None)
        if mc is None:
            from .ops.collectives import gather

            return gather(x, dim=3, cluster_axis=1)
        kw = {"lean_ag": True} if getattr(mc, "_dsv41_lean", False) else {}
        return mc.allgather(x, self.ccl, axis=1, dim=3, **kw)

    def lookup_rm(self, tokens, colsplit=False):
        """token ids [T, 1] -> the full rows [T, 1, D] bf16 ROW_MAJOR (local lookup of the D / cols slice, then one all_gather over the columns).
        ``colsplit``: the ids differ per mesh column (column-split prefill): see ``lookup_rm_colsplit``."""
        if colsplit:
            return self.lookup_rm_colsplit(tokens)
        T = tokens.shape[0]
        e = ttnn.embedding(tokens, self.weight, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)  # [T, 1, D / cols]
        mc = getattr(self, "mc", None)
        if mc is None:
            from .ops.collectives import gather

            return gather(e, dim=-1, cluster_axis=1)
        e = ttnn.reshape(e, [1, 1, T, e.shape[-1]])
        kw = {"lean_ag": True} if getattr(mc, "_dsv41_lean", False) else {}
        g = mc.allgather(e, self.ccl, axis=1, dim=3, **kw)
        return ttnn.reshape(g, [T, 1, g.shape[-1]])


def embed_lookup(table, tokens, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, colsplit=False):
    """ttnn.embedding on a replicated table, or the sharded lookup (+ all_gather) of a ``ShardedEmbeddingTable`` (``colsplit``: the token ids differ per mesh column)."""
    if isinstance(table, ShardedEmbeddingTable):
        return table.lookup(tokens, layout, dtype, colsplit)
    return ttnn.embedding(tokens, table, layout=layout, dtype=dtype)


class DSV41DeviceEmbedding(_tt.DSV41DeviceEmbedding):
    def __init__(self, mesh_device, embed_weight=None, users_per_row=4):
        """``embed_weight``: [vocab, dim] torch tensor; may be None when the cache file already exists."""
        self.md = mesh_device
        if embed_shard_on():
            self.weight = ShardedEmbeddingTable(mesh_device, embed_weight)
        else:
            self.weight = ttnn.as_tensor(
                embed_weight.to(torch.bfloat16) if embed_weight is not None else None,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                cache_file_name=_cache("embed_bf16_rm"),
            )
        # the one-hot pre-mix is a constant: upload it once (host writes are not allowed inside a trace)
        self.pre = ttnn.from_torch(
            torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(users_per_row, 1, 1, 1),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    def forward(self, tokens, override=None, keep=None):
        """tokens [T,1] uint32 -> (streams [T,1,4,D] fp32, pre [T,1,1,4] fp32).
        ``override`` [1,1,T,D] bf16 tile + ``keep`` [1,1,T,1] (1 = keep the table row, 0 = take the override row; the override row is zero where keep = 1): image positions
        of a prompt take the vision encoder's rows instead of the table row of the image token id (``emb * keep + override`` is exact: keep is 0 / 1).
        """
        T = tokens.shape[0]
        src = getattr(
            self, "colsplit_src", None
        )  # the column-split prefill model (its embedding is a copy sharing the table): the ids differ per mesh column
        cs = bool(src is not None and getattr(src, "cs", False))
        if override is None and embed_rm_on():
            if not cs and os.environ.get("DSV41_HEAD_STREAM4", "0") == "1":
                from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

                if _DF.stream4_ok(self.weight, tokens):  # the lookup, concat and tilize below as one program
                    return _DF.stream4(self.weight, tokens), self.pre
            e = ttnn.reshape(
                embed_lookup(self.weight, tokens, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, colsplit=cs),
                [T, 1, 1, DIM],
            )
            return ttnn.to_layout(ttnn.concat([e] * HC, dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32), self.pre
        emb = embed_lookup(self.weight, tokens, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, colsplit=cs)  # [T,1,D]
        if override is not None:
            e2 = ttnn.add(ttnn.multiply(ttnn.reshape(emb, [1, 1, T, emb.shape[-1]]), keep), override)
            emb = ttnn.reshape(e2, [T, 1, emb.shape[-1]])
        h = ttnn.typecast(ttnn.reshape(emb, [T, 1, 1, emb.shape[-1]]), ttnn.float32)
        streams = ttnn.repeat(h, [1, 1, HC, 1])
        return streams, self.pre
