# SPDX-License-Identifier: Apache-2.0
"""Connect Verify to the AC4K model after the prefill and decode views exist."""

import ttnn
from models.demos.blackhole.deepseek_v41_flash.reference.ref_layer import model_args

from ..config import residual_rows
from ..ops.attn_front import front
from ..ops.attn_output.device import AttnOutput
from ..ops.ffn_front.front import FFNFront
from ..ops.lm_head.program import Head
from ..ops.moe.moe_verify_binding import VerifyMoE
from ..ops.qkv_post import post
from ..resources import BlockWorkspace
from . import device
from .compressor import operator, pipeline
from .engram.verify_engram import VerifyEngram
from .graph import ENGRAM, KV, SELECT, Graph
from .indexer import bind
from .indexer.indexer import Weights
from .inputs import RoundInputs
from .l0 import VerifyL0, coefficients
from .l0.rms_table import build_inverse_table
from .l0.verify_rope import VerifyRopeCache


def workspace(md, rows):
    def alloc(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, memory)

    rm = ttnn.ROW_MAJOR_LAYOUT
    r = residual_rows(rows)
    return device.Workspace(
        ctrl=alloc([rows, 32], ttnn.int32, rm),
        attn_ctrl=alloc([1, 32], ttnn.int32, rm),
        xa=alloc([1, 1, 4 * r, 5120], ttnn.float32, memory=ttnn.L1_MEMORY_CONFIG),
        local_streams=alloc([1, 1, r, 20480], ttnn.float32, memory=ttnn.L1_MEMORY_CONFIG),
        streams=alloc([1, 1, r, 20480], ttnn.float32),
        heads=alloc([1, 32, rows, 512], layout=rm),
        empty_ids=alloc([1, 1, rows, 512], ttnn.uint32, rm),
        empty_latent=alloc([1, 1, 32, 512]),
    )


def _entry(model, config, embedding, first_fn, base, scale, gamma):
    md = model.md
    table = model.weights.embedding
    # Only the scalar inverse norms and 24 mHC coefficients per vocabulary row are new.
    values = coefficients(embedding.bfloat16(), first_fn, scale, base)
    coeff = ttnn.from_torch(
        values.reshape(-1, 48),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    inv = build_inverse_table(md, table, 1e-20, None, resident=True)
    rope = VerifyRopeCache(md, model.U, model.max_ctx + 64, config=config)
    return VerifyL0(rope, table, gamma, inv, coeff, model.state.attention[0].wqkv)


def _compression(attn, h, scratch):
    idx = attn.indexer
    projection = attn.c_wcat if attn.ratio == 2 else attn.c_wkv
    weights = operator.Weights(projection, attn.c_norm, idx.wk, idx.k_norm_w)
    history = operator.History(attn.prev_cs, idx.k_cache, idx.k_head)
    return device.Compression(weights, history, pipeline.allocate_outputs(h, attn.ratio, scratch))


def build_verify(model, prefill, embedding, first_fn, mixes):
    md, b, u = model.md, model.B, model.U
    graph = Graph(b)
    if graph.rows != model.workspace.verify_rows:
        raise ValueError("Verify capacity must match the model workspace")
    pool = model.state.pool
    if model.layer_ids != list(range(40)) or set(model.state.indexers) != set(SELECT):
        raise ValueError("Ac4kVerify requires all 40 layers and the eight decode indexers")
    if pool.ring_rows != 288 or pool.pool.dtype != ttnn.fp8_e4m3:
        raise ValueError("Ac4kVerify requires the shared FP8 KV pool with 288 ring rows")
    if any(not idx.cs for idx in model.state.indexers.values()):
        raise ValueError("Ac4kVerify requires column-sharded index keys (DSV41_IDX_KEY_SHARD=all)")
    if not isinstance(model.weights.embedding, ttnn.Tensor):
        raise ValueError("Ac4kVerify requires the replicated BF16 embedding (DSV41_EMBED_SHARD=0)")
    if model.weights.head.head_w.dtype != ttnn.bfloat8_b or any(
        a.wqkv.dtype != ttnn.bfloat8_b for a in model.state.attention.values()
    ):
        raise ValueError("Ac4kVerify requires BFP8_B attention and vocabulary projections")

    config = model_args()
    ws = workspace(md, graph.rows)
    inputs = RoundInputs(md, graph, ws, model.weights.engram_tables, model.host_rows, pool, model.max_ctx)
    af_ws = front.Workspace(md, b)
    qp_ws = post.Workspace(md, b)
    af, qp, cp, at, ao, ff, engram = {}, {}, {}, {}, {}, {}, {}
    moe = VerifyMoE(model, graph, ff, prefill=prefill)
    compressor_scratch = None
    for i, layer in model.weights.layers.items():
        a = model.state.attention[i]
        attn_mix, ffn_mix = mixes[i]
        gamma = layer.mhc_attn._norm_weight(layer.attn_norm_w, u)
        if i == 0:
            entry = _entry(model, config, embedding, first_fn, *attn_mix, gamma)
            ao[i] = AttnOutput(md, a.wo_a, a.wo_b, b)
        else:
            af[i] = front.AttnFront(af_ws, i, gamma, layer.mhc_attn._w.fn_T, *attn_mix, a.wqkv)
            ao[i] = ao[0].bind(a.wo_a, a.wo_b)
        qp[i] = post.QKVPost(qp_ws, i, a.q_norm, a.kv_norm, a.wq_b)
        at[i] = device.Attention(pool.pool, pool.page_table, a.sp_sink, pool.ring_base(i), pool.num_pages)
        params = (layer.mhc_ffn._norm_weight(layer.ffn_norm_w, u), layer.mhc_ffn._w.fn_T, *ffn_mix)
        ff[i] = ff[0].bind(*params) if i else FFNFront(md, b, *params, local_hidden=moe.parallel_shared is not None)
        if i in KV:
            cp[i] = _compression(a, af_ws.h, compressor_scratch)
            compressor_scratch = cp[i].outputs
        if i in ENGRAM:
            e = model.weights.engram[i]
            engram[i] = VerifyEngram(md, b, i, inputs.phrases, ws.ctrl, e.wkv_T, e._w_scaled, previous=engram.get(1))

    weights = {i: Weights(idx.wq_b, idx.wproj) for i, idx in model.state.indexers.items()}
    indexer = bind.from_components(graph, md, entry, af, qp, cp, weights)
    head = Head(md, b, model.weights.head.norm_w, model.weights.head.head_w)
    ops = device.Components(entry, engram, af, qp, cp, indexer, at, ao, ff, moe, head)
    verify = device.build(md, b, ws, ops, inputs)
    # Every layer finishes consuming these tensors before the sampling
    # handoff. A following graph can bind its own weights to the same storage.
    verify.block_workspace = BlockWorkspace(af_ws, qp_ws, ao[0], ff[0])
    verify.model_state = model.state
    verify.weights = model.weights
    return verify
