# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DP4 attention for the 1024-row P model, cold or after one APC block.

Each TP8 group owns one request, 256 rows in natural order. A chip keeps its
32 queries. The window, compressed KV and index keys are TP-replicated within
the group. Each trace has a fixed prefix length. Causal indices exclude all
padding after the last real query.
"""

from copy import copy
from functools import partial

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import p_store
from models.demos.deepseek_v41_flash_d_p.tt import ccl
from models.demos.deepseek_v41_flash_d_p.tt.attention import SENTINEL, WINDOW
from models.demos.deepseek_v41_flash_d_p.tt.ccl import dealloc
from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM, TP_AXIS
from models.demos.deepseek_v41_flash_d_p.tt.compressor import SharedCompressRope
from models.demos.deepseek_v41_flash_d_p.tt.cores import from_torch, sub_cores, to_rm
from models.demos.deepseek_v41_flash_d_p.tt.indexer import topk_large_indices
from models.demos.deepseek_v41_flash_d_p.tt.model import Keep
from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy, pages_of

_GROUPS, _TP, _ROWS = 4, 8, 256
_CHUNK = _GROUPS * _ROWS


def _window_ids(start=0):
    """The hit table starts with the preceding 128 window rows, in order."""
    q = torch.arange(_ROWS).view(-1, 1) + min(start, WINDOW)
    pos = (q + 1 - WINDOW).clamp_min(0) + torch.arange(WINDOW)
    return torch.where(pos <= q, pos, SENTINEL).to(torch.int32).view(1, 1, _ROWS, WINDOW)


def _rope_tile(t, first, rows, stride):
    """Slice P's rotary table at the same absolute positions on every TP group."""
    width = int(t.shape[-1])
    shape = [1, 1, rows, width]
    if t.layout == ttnn.TILE_LAYOUT:
        # P's own plain and YaRN tables are already tiled.
        pages = width // 32
        return pages_of(t, (first // 32) * pages, (rows // 32) * pages, shape)
    rm = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), t.dtype, t.layout, t.device(), DRAM)
    page_copy(t, rm, first, 0, 1, nb=rows, ss=stride, ds=1)
    tile = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(rm))
    dealloc(rm)
    return tile


class _GroupRope:
    """Static slices for one graph. Block calls use offsets relative to its start."""

    def __init__(self, source, start=0):
        self.trans = source.trans
        self.trans_inv = getattr(source, "trans_inv", None)
        ratio = getattr(source, "ratio", 1)
        # SharedCompressRope reads the uncompressed compact table at r*j.
        # CompressRope has already selected these positions at model load.
        stride = ratio if isinstance(source, SharedCompressRope) else 1
        first = (start // ratio) * stride
        self.full = tuple(_rope_tile(t, first, _ROWS // ratio, stride) for t in (source.cos, source.sin))
        self.split = None
        if not hasattr(source, "ratio"):
            self.split = tuple(
                ttnn.mesh_partition(t, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM) for t in self.full
            )

    def rows(self, start, length, tp_split=False):
        if start != 0 or length != int(self.full[0].shape[2]) * _GROUPS:
            raise ValueError(f"Invalid DP4 RoPE range ({start}, {length})")
        return self.split if tp_split else self.full

    def free(self, *tensors):
        # The release calls free after each use. These rows live across replays.
        pass

    def close(self):
        for t in self.full + (self.split or ()):
            dealloc(t)


class DpAttention:
    """Install on detached P blocks before warm-up. Call begin/end around each forward."""

    def __init__(self, p_model, sink, start=0):
        mesh, cfg = p_model.mesh, p_model.cfg
        if start not in (0, 512):
            raise ValueError("DP4 attention supports start 0 or 512")
        self.start = start
        if tuple(mesh.shape) != (_GROUPS, _TP) or p_model.chunk != _CHUNK or not p_model.own:
            raise ValueError("DP4 requires the 1024-row own-rows P model on a logical 4 × 8 mesh")
        if cfg.window != WINDOW or cfg.index_topk != 512 or sink.store._lut is None:
            raise ValueError("DP4 requires the P 128-row window, top-512 and FP8 paged history")
        # Every visible block fits in the candidate set, even at ratio 1.
        if cfg.cand_source >= 0 and cfg.cand_block * cfg.cand_topk_blocks < start + _ROWS:
            raise ValueError("DP4 requires all visible keys to fit in the reindex candidate set")
        self.mesh, self.sink = mesh, sink
        self._ropes, self._ids, self._rounded = {}, {}, {}
        self._history, self._keys, self._indices = {}, {}, {}
        # P's top-k splits a score row between cores based on its physical
        # width and reads the valid width from a device scalar. Cold ratio-2
        # has exactly k scores. Keep the same split and tie order as P.
        self._cold_k = None
        if not start:
            self._cold_k = from_torch(
                torch.tensor([[cfg.index_topk]], dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
        self._window = from_torch(
            _window_ids(start),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 2)),
        )

    def _local(self, module):
        local = copy(module)
        key = id(module.rope)
        if key not in self._ropes:
            self._ropes[key] = _GroupRope(module.rope, self.start)
        local.rope = self._ropes[key]
        return local

    def install(self, block):
        """Share the original tensors and replace only the DP block's attention steps."""
        block.fns = dict(block.fns)
        block._lean_ov = None
        block.q_a = copy(block.q_a)
        block.kv = self._local(block.kv)
        block.attention = self._local(block.attention)
        block.fns["kv"] = partial(self._kv, block)
        block.fns["attention"] = partial(self._attention, block)
        if block.compressor is not None:
            block.compressor = self._local(block.compressor)
            r = block.compressor.ratio
            if r not in (1, 2) or not block.compressor.stock or not block.compressor.full_rows:
                raise ValueError("DP4 requires stock RoPE and own-row compression at ratio 1 or 2")
            n = _ROWS // r
            if n not in self._ids:
                self._ids[n] = from_torch(
                    torch.arange(n, dtype=torch.int32).view(1, n),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh,
                    memory_config=DRAM,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
            block.fns["compressor"] = partial(self._compressor, block)
        if block.indexer is not None:
            block.indexer = self._local(block.indexer)
            # Reuse the low-bit query scratch only after its previous score.
            # Keep the SP indexers' persistent query buffers untouched.
            block.indexer._rounded = self._rounded
            block.fns["indexer"] = partial(self._indexer, block)

    def begin(self):
        if self._history or self._keys or self._indices:
            raise RuntimeError("Call DpAttention.end() before starting a new batch")

    def end(self):
        for table in (self._indices, self._keys, self._history):
            for t in table.values():
                dealloc(t)
            table.clear()

    def close(self):
        self.end()
        self.sink = None
        for rope in self._ropes.values():
            rope.close()
        self._ropes.clear()
        for table in (self._ids, self._rounded):
            for t in table.values():
                dealloc(t)
            table.clear()
        if self._window is not None:
            dealloc(self._window)
            self._window = None
        if self._cold_k is not None:
            dealloc(self._cold_k)
            self._cold_k = None

    @staticmethod
    def _kv(block, ctx, x):
        # q_a generated both projections together. Keep the original KV norm and RoPE.
        p = ctx.extra.pop("attn_proj")
        kv = block.kv.from_proj(p, ctx.start)
        dealloc(p)
        return kv

    def _compressor(self, block, ctx, x):
        # TtCompressor's own-row path with the pre-pool projection routed to
        # this batch's sink, independently of the process-wide SP tail.
        c, i = block.compressor, block.layer
        part = c._mm(x, c.proj_w, dtype=ttnn.float32)
        p = ccl.all_gather(part, 2, TP_AXIS)
        dealloc(part)
        if c.ratio == 2:
            self.sink.projection(i, p)
            pooled = c._pool(p)
            dealloc(p)
        else:
            pooled = p
        latent = c.norm(pooled)
        dealloc(pooled)
        n = _ROWS // c.ratio
        ckv, key = c._rope_stock(latent, *c.rope.rows(0, n * _GROUPS))
        self.sink.compressed(i, ckv, key)
        self._history[i] = self._fp8_history(i, ckv, c.ratio)
        self._keys[i] = self._score_keys(i, key, c.ratio)
        dealloc(ckv)
        dealloc(key)
        return Keep()

    def _fp8_history(self, layer, ckv, ratio):
        """The same conversion and row order as P's KVCache.append, scoped to this TP group."""
        n = _ROWS // ratio
        current = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n, 512]), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
        )
        rows = to_rm(ckv, memory_config=DRAM)
        p_store.scatter_lut(current, rows, self._ids[n], self.sink.store._lut)
        dealloc(rows)
        if not self.start:
            return current
        # A restore skips idle groups. Initialize their entire prefix from
        # local pad tokens so no chip feeds uninitialized bytes into SDPA.
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, (self.start + _ROWS) // ratio, 512]),
            ttnn.fp8_e4m3,
            ttnn.ROW_MAJOR_LAYOUT,
            self.mesh,
            DRAM,
        )
        page_copy(current, out, 0, 0, n, nb=1 + self.start // _ROWS, ss=0, ds=n)
        dealloc(current)
        self.sink.load_history(layer, out)
        return out

    def _score_keys(self, layer, key, ratio):
        # Preserve the valid width (start + 1024)/r. For cold ratio-2,
        # one extra copy makes the physical width exceed k. The padded
        # copy is excluded by both indexer_score_dsa and top-k.
        n = _ROWS // ratio
        copies = _GROUPS + self.start // _ROWS + int(not self.start and ratio == 2)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, copies * n, 128]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, self.mesh, DRAM
        )
        tmp = []
        src = self.sink.store._key_tiles(key, tmp)
        tiles = n // 32 * 4
        page_copy(src, out, 0, 0, tiles, nb=copies, ss=0, ds=tiles)
        self.sink.store._free(tmp, keep=(key,))
        if self.start:
            self.sink.load_keys(layer, out)
        return out

    def _indexer(self, block, ctx, x, qr, *compressed):
        ix = block.indexer
        ix.qr_twin = block.q_a.twin_out if block.q_a.twin else None
        weights = ix.gates(x)
        q = ix.query(qr, 0)
        kept = False
        if ix.q_bfp4:
            if q.dtype == ttnn.bfloat4_b:
                kept = ix._q_kept
            else:
                rounded, kept = ix._round(q, "query")
                dealloc(q)
                q = rounded
        # The non-ring score uses the original query/weight tensors, work
        # units and compression ratio. Only the TP coordinate contributes
        # to each chip's causal offset. Reindexing sees every candidate here.
        width = (self.start + _CHUNK) // ix.ratio
        scores = ttnn.bringup.indexer_score_dsa(
            q,
            self._keys[block.kv_src],
            weights,
            chunk_start_idx=self.start,
            key_compression_ratio=ix.ratio,
            program_config=ix.score_cfg,
            compute_kernel_config=ix.score_ckc,
            kv_len=width,
            seq_shard_axes=[TP_AXIS],
        )
        if not kept:
            dealloc(q)
        dealloc(weights)
        if width == ix.topk:
            top = topk_large_indices(scores, k=ix.topk, valid_length_tensor=self._cold_k)
        else:
            top = topk_large_indices(scores, k=ix.topk, valid_length=width)
        dealloc(scores)
        index = ttnn.concat([self._window, top], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
        dealloc(top)
        self._indices[block.layer] = index
        return Keep(index)

    def _attention(self, block, ctx, qr, kv, *rest):
        a = block.attention
        tile = ccl.all_gather(kv, 2, TP_AXIS)
        self.sink.window(block.layer, tile)
        window = to_rm(tile, memory_config=DRAM)
        dealloc(tile)
        if self.start:
            # Keep the BF16 APC halo. Decode's FP8 ring has a separate lifetime.
            current = window
            window = ttnn.concat(
                [self.sink.halos[block.layer], current], dim=2, memory_config=DRAM, sub_core_grids=sub_cores()
            )
            dealloc(current)
        cos, sin = a._rope_rows(0, _CHUNK)
        q = a._q(qr, cos, sin)
        if block.kv_src is None:
            o = a._sdpa(q, window, self._window)
        else:
            o = a._sdpa(q, self._history[block.kv_src], self._indices[block.idx_src], window=window)
        dealloc(q)
        dealloc(window)
        out = a._out(o, cos, sin)
        dealloc(o)
        return out
