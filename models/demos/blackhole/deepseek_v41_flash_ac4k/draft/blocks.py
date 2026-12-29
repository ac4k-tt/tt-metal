# SPDX-License-Identifier: Apache-2.0
"""Bind the three position-major MTP layers to the AC4K static layer operators."""

from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused
from models.demos.blackhole.deepseek_v41_flash.tt.mtp import BLOCK, L_D, NH, NOISE_ID

from ..config import residual_rows
from ..ops import draft_router
from ..ops.attn_front import front
from ..ops.attn_output.device import AttnOutput
from ..ops.buffers import circular_buffer
from ..ops.ffn_front.front import FFNFront
from ..ops.ffn_post import program as ffn_post
from ..ops.qkv_post import post

DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
BF, FP = ttnn.bfloat16, ttnn.float32


class DraftBlocks:
    @staticmethod
    def compatible(draft):
        """Only the BFP8_B attention readers and FP32 residuals fit this program."""
        from ..layer import _STREAM_BF16

        if _STREAM_BF16 or any(layer.stream_bf16 for layer in draft.layers):
            return False
        for a in draft.attn:
            for w in (a.wqkv, a.wq_b, a.wo_a, a.wo_b):
                if (
                    w.dtype != ttnn.bfloat8_b
                    or w.layout != TILE
                    or w.memory_config() != DRAM
                    or w.buffer_page_size() != 1088
                ):
                    return False
        return True

    def __init__(self, draft, mixes, *, scratch=None):
        md = draft.md
        self.users = u = draft.U
        self.rows = r = 6 * u
        self.residual_rows = residual_rows(r)
        self.valid = t = BLOCK * u
        batch = u * 4

        def alloc(shape, dtype=BF, layout=TILE, memory=DRAM):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, memory)

        def rep(value, dtype=ttnn.int32, layout=RM):
            return ttnn.from_torch(
                value.contiguous(),
                dtype=dtype,
                layout=layout,
                device=md,
                memory_config=DRAM,
                mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            )

        # Dense row-wise operators consume one physical tile. Its trailing U
        # rows are scratch, never routed, written to a cache or exposed as output.
        h = torch.zeros(r, 32, dtype=torch.int32)
        h[1, 2:4] = torch.tensor([(1 << u) - 1, r])
        h[1, 4 : 4 + u] = torch.arange(u) * 6 * 256 + 6
        self.ctrl = rep(h)
        # The projection consumes Verify's compact position header. All
        # groups are physically dense here, irrespective of the routing mask.
        slots = torch.zeros(1, 32, dtype=torch.int32)
        slots[0, :u] = 1
        slots[0, 4 : 4 + u] = 6
        self.output_ctrl = rep(slots)
        self.tokens = alloc([t, 1], ttnn.uint32, RM)
        self.hidden = ttnn.zeros([1, 1, self.residual_rows, 5120], dtype=BF, layout=TILE, device=md, memory_config=DRAM)
        self.initial = rep(torch.tensor([1.0, 0, 0, 0]).repeat(self.residual_rows, 1, 1, 1), FP, TILE)
        self.pairs = alloc([r, 64], BF, RM, L1)
        self.cos, self.neg_sin = [alloc([r, 32], BF, RM, L1) for _ in range(2)]
        self.mask = alloc([2 * u, 1, 1 + 3 * (NH - 1), L_D])
        self.pt = rep(torch.arange(u).repeat(2).reshape(-1, 1))
        self.af = scratch.front if scratch else front.Workspace(md, batch, taps=())
        self.qp = post.Workspace(
            md, batch, heads_memory=DRAM, queries_per_page=3, scratch=scratch.qkv if scratch else None
        )
        self.moe = draft.layers[0].moe.decode.native.padded(r)
        # Width-specific history updates and the initial Prefill handoff
        # publish the same four-bit mask for the shared proposal trace.
        self.activity = None
        if draft_fused.flag("DSV41_DRAFT_NORMS") and draft_fused.wm_rows_fused(r):
            self.activity = rep(torch.tensor([[(1 << u) - 1] + [0] * 31], dtype=torch.int32))
            self.moe.activity = self.activity
        self.router = (
            draft_router.prepare
            if self.activity is not None and tuple(md.shape) == (4, 8) and draft_router.supported()
            else None
        )
        self.front, self.project, self.output, self.ffn = [], [], [], []
        output = scratch.attention_output if scratch else None
        ffn = scratch.ffn if scratch else None
        for layer, (attn_mix, ffn_mix) in zip(draft.layers, mixes, strict=True):
            a = layer.attention
            gamma = layer.mhc_attn._norm_weight(layer.attn_norm_w, u)
            self.front.append(front.AttnFront(self.af, None, gamma, layer.mhc_attn._w.fn_T, *attn_mix, a.wqkv))
            self.project.append(post.QKVPost(self.qp, None, a.q_norm, a.kv_norm, a.wq_b))
            if output is None:
                output = AttnOutput(md, a.wo_a, a.wo_b, batch)
            self.output.append(output.bind(a.wo_a, a.wo_b, proposal_rows=t))
            gamma = layer.mhc_ffn._norm_weight(layer.ffn_norm_w, u)
            args = (gamma, layer.mhc_ffn._w.fn_T, *ffn_mix)
            ffn = ffn.bind(*args, full_rows=True) if ffn else FFNFront(md, batch, *args, full_rows=True)
            self.ffn.append(ffn)
            layer.moe.decode.buffers = self.moe

    def residuals(self):
        # These are scratch addresses within the captured proposal trace.
        # Retaining them between graphs would pin 36/40 KiB per bank during
        # the Verify Indexer. Every byte used by a consumer is produced here.
        def allocate(rows, width):
            return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, width]), FP, TILE, self.ctrl.device(), L1)

        return allocate(self.residual_rows, 20480), allocate(self.residual_rows * 4, 5120)

    def prepare(self, draft, token, frontier, streams):
        tables = draft.state.rope.t
        io = [
            token,
            frontier,
            draft.embed_w,
            tables["C"],
            tables["S"],
            draft.state.t["mask"],
            self.tokens,
            streams,
            self.pairs,
            self.cos,
            self.neg_sin,
            self.mask,
        ]
        grid = ttnn.num_cores_to_corerangeset(self.rows + 80, draft.md.compute_with_storage_grid_size(), row_wise=True)
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(ttnn.corerange_to_cores(grid, row_wise=True)):
            rt[c.x][c.y] = [i]
        ct = [self.users, NOISE_ID, int(self.mask.shape[2])]
        for i in (0, 1, 2, 3, 5, 6, 7, 8, 11):
            ct.extend(ttnn.TensorAccessorArgs(io[i]).get_compile_time_args())
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("block_inputs.cpp")),
            core_ranges=grid,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=[t.buffer_address() for t in io],
            config=ttnn.WriterConfigDescriptor(),
        )
        program = ttnn.ProgramDescriptor(
            kernels=[kernel], cbs=[circular_buffer(grid, 0, 1, 14 * 1024, ttnn.bfloat16)], semaphores=[]
        )
        ttnn.generic_op(io, program)

    def attention(self, a, q):
        return ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            a.cache,
            a.cache,
            page_table_tensor=self.pt,
            is_causal=False,
            attn_mask=self.mask,
            attention_sink=a.sinks,
            scale=a.scale,
            program_config=a._sdpa_cfg(a._k_chunk),
            compute_kernel_config=a.ckc_sdpa,
            memory_config=DRAM,
        )

    def finish(self, f, y, xa):
        # One program returns the pre-normalization hidden rows needed
        # by both confidence and the LM head.
        ffn_post.build(xa, y, f.comb, f.post, f.pre, self.ctrl, self.hidden, collapse=True)()
        return ttnn.reshape(self.hidden, [1, 1, self.valid, 5120], [1, 1, 32, 5120])

    def run(self, draft, token, frontier):
        streams, xa = self.residuals()
        self.prepare(draft, token, frontier, streams)
        pre = self.initial
        for i, layer in enumerate(draft.layers):
            self.front[i](streams, pre, self.ctrl)
            q, _ = self.project[i](
                self.af.qa_k0, self.ctrl, {0: dict(pairs=self.pairs)}, draft_cache=layer.attention.cache
            )
            heads = self.attention(layer.attention, q)
            self.output[i](
                heads, self.cos, self.neg_sin, self.output_ctrl, streams, self.af.post, self.af.comb, self.af.pre, xa
            )
            ttnn.deallocate(heads)
            f = self.ffn[i]
            f(xa, self.af.pre, self.ctrl)
            if self.router is None:
                shared = layer.shared_tp.forward(f.h)
                routes = None
            else:
                routes = self.router(f.h, layer.moe.gate, layer.shared_tp, self.activity)
                shared = routes.partial
            y = layer.moe.forward(f.h, f.rm, forced_routing=routes, fold=shared)
            ttnn.deallocate(shared)
            if i + 1 == len(draft.layers):
                hidden = self.finish(f, y, xa)
            else:
                # Both consumers of the previous streams have completed.
                _, pre = ffn_post.build(xa, y, f.comb, f.post, f.pre, self.ctrl, streams)()
        ttnn.deallocate(xa)
        ttnn.deallocate(streams)
        return self.tokens, hidden
