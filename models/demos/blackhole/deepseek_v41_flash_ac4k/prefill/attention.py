# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_attn as FA
from models.demos.blackhole.deepseek_v41_flash.tt import pf_tune
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_attention as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM, LOCAL_HEADS, WINDOW

from ..attention import DSV41CompressedAttention


class DSV41PrefillAttention(_tt.DSV41PrefillAttention):
    def __init__(self, attn, attn_sink: torch.Tensor, q_chunk=None, k_chunk=None, users=None):
        """attn: built DSV41Attention / DSV41CompressedAttention (decode); attn_sink: [64] host tensor of the layer. ``users``: users per mesh row of the prefill
        (default: the decode's; fewer = interleaved prefill of a few users per row, ``DSV41_PREFILL_UP``)."""
        self.a = attn
        self.md = attn.mesh_device
        self.U = users or attn.T
        self.compressed = isinstance(attn, DSV41CompressedAttention)
        self.ratio = attn.ratio if self.compressed else 0
        pf_tune.p64(attn.mesh_device)  # constant created outside any trace capture
        md = self.md
        rows, cols = attn.rows, attn.cols
        # sink for the prefill SDPA: [1, 8 local heads, 1, 1] per column, pre-divided by the softmax scale (the kernel multiplies by it)
        sink = (attn_sink.float() / attn.scale).reshape(1, cols * LOCAL_HEADS, 1, 1)
        self.sink = ttnn.from_torch(
            sink,
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 1), mesh_shape=(rows, cols)),
        )
        self.last_lat = (
            None  # [U,1,Sc_pad,512] latents of the last prefill (owner layers; readers use ``source.pre.last_lat``)
        )
        self.rs_tokens = False  # column-split mode (DSV41PrefillLayer.forward_cols): the attention output is reduce-scattered over tokens
        self.halo = None  # [U,1,128,512] kv rows (post RoPE) of the 128 positions before the next chunk (None before the first chunk)
        self.lat_all = None  # owner layers: [U,1,L,512] latents of every group closed so far (RoPE'd)
        self.dyn = None  # DynCtx: traced-chunk mode (forward_dyn)
        self.lat_buf = None  # [U,1,Lmax,512] FIFO of latents (kv-source layers, traced-chunk mode)
        self.state_sink = None  # optional callable(self, kv, lat, cs, s0, C, h) called once per chunk; replaces the dense decode-cache write
        self.sparse = None  # tt/prefill_sparse.py ``DSV41PrefillSparse`` (env DSV41_PF_SPARSE=1): indexer top-512 + sparse_sdpa once more than 512 compressed entries are visible
        self._lat_pre = None  # pooled latents of the chunk before RoPE (the indexer keys derive from them)
        self.tap = None  # dict -> keeps intermediates (qh, kv, o_raw, c, part) for diagnostics

    def alloc_dyn(self, ctx):
        """Attach the per-chunk context and allocate this layer's persistent halo (+ latent FIFO for kv-source layers)."""
        self.dyn = ctx
        a, U = self.a, self.U
        if FA.on("DSV41_FA_QPRE") or FA.on(
            "DSV41_FA_POST"
        ):  # persistent fused-glue buffers: allocated here, before any trace capture
            FA.q_pad_bufs(self.md, U, ctx.C)
            FA.post_buf(self.md, U * ctx.C, LOCAL_HEADS)
        if FA.on("DSV41_FA_IDS"):
            FA.idx_bufs(self.md, U, ctx.C)
        z = lambda shape: ttnn.from_torch(
            torch.zeros(*shape),
            device=self.md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )
        rows = tuple(self.md.shape)[0]
        # users differ per mesh row but the content starts as zeros: replicate then it is overwritten SPMD by the first chunk
        from models.demos.blackhole.deepseek_v41_flash.tt.prefill_dyn import memitem

        shared = None if getattr(ctx, "share", None) is None else ctx.share["halo"].get(id(self))
        with memitem(self.md, "halo"):
            if (
                shared is not None
            ):  # slot-bucket context (DSV41_PREFILL_SLOT_BUCKETS): slots 0..U-1 of the main context's halo, same buffer
                from .model import DSV41PrefillModel

                self.halo = DSV41PrefillModel.slot_prefix_view(shared, U)
            else:
                self.halo = z([U, 1, WINDOW, HEAD_DIM])
        del rows
        if self.sparse is not None:
            self.sparse.alloc_dyn(ctx)
        # the dense FIFO of latents is only read by the dense path: when the sparse path is active (dyn_on) its kv table holds the latents, so skip the
        # [U,1,L,512] bf16 buffer (~160 MiB/bank at 64k, U=8)
        sparse_on = self.sparse is not None and self.sparse.dyn_on
        with memitem(self.md, "lat_buf(dense latent FIFO)"):
            self.lat_buf = (
                z([U, 1, ctx.L[self.ratio], HEAD_DIM])
                if (self.compressed and a.source is None and not sparse_on)
                else None
            )
