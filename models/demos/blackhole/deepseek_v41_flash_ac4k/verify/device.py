# SPDX-License-Identifier: Apache-2.0
"""Bind model-owned tensors to all 40 layers before capture."""

from dataclasses import dataclass
from functools import partial
from typing import Any

from .graph import ENGRAM, KV, SELECT, Ac4kVerify, Graph


@dataclass(frozen=True)
class Workspace:
    ctrl: Any  # VerifyL0 packed header
    attn_ctrl: Any  # Attention mask/count/physical position page
    xa: Any  # AttnOutput FP32 [1,1,4T,5120]
    local_streams: Any  # FFNPost to AttnFront and AttnOutput, interleaved L1
    streams: Any  # FFNPost FP32 [1,1,T,20480]
    heads: Any  # Attention BF16 [1,32,T,512]
    empty_ids: Any  # ignored in window-only layers
    empty_latent: Any  # ignored outside a source layer


@dataclass(frozen=True)
class Compression:
    weights: Any
    history: Any
    outputs: Any


@dataclass(frozen=True)
class Attention:
    pool: Any
    table: Any
    sink: Any
    ring_base: int
    page_count: int


@dataclass(frozen=True)
class Components:
    entry: Any
    engram: dict
    attn_front: dict
    qkv_post: dict
    compressors: dict
    indexer: Any
    attention: dict
    attn_output: dict
    ffn_front: dict
    moe: Any
    head: Any


def validate(graph, ops):
    for parts, expected in (
        (ops.engram, ENGRAM),
        (ops.attn_front, range(1, 40)),
        (ops.qkv_post, range(40)),
        (ops.compressors, KV),
        (ops.attention, range(40)),
        (ops.attn_output, range(40)),
        (ops.ffn_front, range(40)),
    ):
        if set(parts) != set(expected):
            raise ValueError(f"layer bindings differ: {set(parts) ^ set(expected)}")
    if len(ops.moe.layers) != 40:
        raise ValueError("partial MoE binding")
    if graph != ops.indexer.graph or graph.max_num_seqs != ops.moe.control.capacity.max_num_seqs:
        raise ValueError("mixed graph capacities")
    for layer in SELECT:
        if ops.indexer.ids_for(layer) is None:
            raise ValueError(f"unbound indexer L{layer}")


def factories(graph, ws, ops):
    """Each binding reads the output buffers of its producers."""
    from ..ops.attention import fused
    from .compressor import pipeline
    from ..ops.ffn_post import program as ffn_post

    ctrl = ws.ctrl
    live = ops.entry.outputs

    def verify_l0():
        return ops.entry.forward(ctrl)

    def inputs(i):
        return (ops.engram[i].y if i in ENGRAM else ws.local_streams, ops.ffn_front[i - 1].pre)

    def engram(g, layer):
        i = layer.index
        return partial(ops.engram[i], ws.streams, ops.ffn_front[i - 1].pre)

    def front(g, layer):
        i = layer.index
        # QKV receives H through the in-program relay. Only the select
        # layers (including all compressor sources) need its L1 copy.
        return partial(ops.attn_front[i], *inputs(i), ctrl, publish_h=i in SELECT)

    def qkv(g, layer):
        i = layer.index
        operand = live.qa_k0 if i == 0 else ops.attn_front[i].ws.qa_k0
        return partial(ops.qkv_post[i], operand, ctrl, live.rope)

    def compress(g, layer):
        i = layer.index
        source = ops.compressors[i]
        return partial(
            pipeline.forward,
            ops.attn_front[i].ws.h,
            ops.indexer.indexer.ctrl,
            source.weights,
            source.history,
            # Both ratios use compressed pairs. Ratio two may need a slot predecessor.
            live.rope[2],
            outputs=source.outputs,
        )

    def attention(g, layer):
        i = layer.index
        a = ops.attention[i]
        source = layer.kv_source
        case = dict(
            ratio=0 if source is None else (1 if source == 20 else 2),
            offset=KV.index(source) * 64 if source is not None else 0,
            source=source == i,
        )
        case.update(ring_base=a.ring_base, page_count=a.page_count)
        ids = ops.indexer.ids_for(i)
        if (ids is None) != (layer.id_source is None):
            raise ValueError("wrong index source")
        values = dict(
            q=ops.qkv_post[i].ws.heads,
            ctrl=ws.attn_ctrl,
            sink=a.sink,
            pool=a.pool,
            table=a.table,
            ids=ws.empty_ids if ids is None else ids,
            lat=ops.compressors[i].outputs.latent if i in KV else ws.empty_latent,
            out=ws.heads,
        )
        return partial(fused.attention, values, case)

    def output(g, layer):
        i = layer.index
        if i == 0:
            p = live.attn_output
            x = p.x
        else:
            p = ops.attn_front[i].ws
            x, _ = inputs(i)
        rotation = (
            (live.attn_output.cos, live.attn_output.neg_sin)
            if i < 2
            else (live.rope[1]["cos"], live.rope[1]["neg_sin"])
        )
        return partial(ops.attn_output[i], ws.heads, *rotation, ws.attn_ctrl, x, p.post, p.comb, p.pre, ws.xa)

    def ffn(g, layer):
        i = layer.index
        pre = live.attn_output.pre if not i else ops.attn_front[i].ws.pre
        return partial(ops.ffn_front[i], ws.xa, pre, ctrl)

    def post(g, layer):
        i = layer.index
        f = ops.ffn_front[i]
        if ops.moe.front[i] is not f:
            raise ValueError("MoE is not consuming FFNFront")
        # Keep a single write. The two Engram inputs and LMHead consume
        # the original DRAM layout. Ordinary layer boundaries stay in L1.
        target = ws.streams if i + 1 in ENGRAM or i == 39 else ws.local_streams
        return ffn_post.build(ws.xa, ops.moe.output, f.comb, f.post, f.pre, ctrl, target)

    def head(g, layer):
        return partial(ops.head.run, ws.streams, ops.ffn_front[39].pre, ctrl)

    return dict(
        VerifyL0=lambda g, layer: verify_l0,
        Engram=engram,
        AttnFront=front,
        QKVPost=qkv,
        Compressor=compress,
        Indexer=ops.indexer,
        Attention=attention,
        AttnOutput=output,
        FFNFront=ffn,
        MoE=ops.moe,
        FFNPost=post,
        LMHead=head,
    )


def attention_control(graph, packed):
    """The short Attention control page is different from the VerifyL0 descriptor."""
    import torch

    h = packed.view(4, graph.rows, 32)
    words = torch.zeros(4, 32, dtype=torch.int32)
    lengths = h[:, 1, 4 : 4 + graph.slots] & 255
    active = (h[:, 1, 2:3] >> torch.arange(graph.slots)) & 1
    limits = h[:, 2, : graph.slots]
    counts = active * torch.where(limits > 0, limits, lengths)
    words[:, : graph.slots] = active
    words[:, 4 : 4 + graph.slots] = counts
    valid = (torch.arange(6) < counts[..., None]).reshape(4, graph.rows)
    words[:, 8 : 8 + graph.rows] = h[:, 2, 8 : 8 + graph.rows].masked_fill(~valid, -1)
    return words


def build(mesh, max_num_seqs, ws, ops, inputs):
    """Bind after all graph-owned tensors have been allocated on the logical DP4xTP8 mesh.

    The existing control upload carries the slot tokens and committed
    lookbacks. The graph prepares both layers' phrase pages on device.
    """
    import ttnn

    if tuple(mesh.shape) != (4, 8):
        raise ValueError("expected logical DP4 x TP8")
    graph = Graph(max_num_seqs)
    validate(graph, ops)
    mapper = ttnn.ShardTensor2dMesh(mesh, dims=(0, None), mesh_shape=(4, 8))

    ops.entry.consumer_controls = (ws.attn_ctrl, ops.indexer.indexer.ctrl, ops.moe.control.control)

    def upload(packed, masks, counts, cq_id, *, history=None):
        inputs.stage(packed, counts, history=history)
        host = ttnn.from_torch(packed, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, ws.ctrl, cq_id=cq_id)

    from .state import VerifyState

    return Ac4kVerify(
        mesh,
        graph,
        factories(graph, ws, ops),
        upload,
        ops.head.out,
        state=VerifyState(ops.indexer, ops.compressors, inputs.commit),
        prepare_phrases=inputs.device_rows.prepare,
        control=ws.ctrl,
        draft_packets=inputs.device_rows.packets,
        slot_page=ws.attn_ctrl,
        taps=ops.attn_front[37].ws.taps,
    )
