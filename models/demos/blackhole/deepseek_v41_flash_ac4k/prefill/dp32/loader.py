# SPDX-License-Identifier: Apache-2.0
"""Load the model's DP32 layer bindings once, before any graph exists."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ...moe_weights import load_router_weights
from ...resources import ModelWeights
from ...upstream.flash_d_p.reference.weights import EngramTable
from ...upstream.flash_d_p.tt.attention import TtWindowAttention, attention_weights
from ...upstream.flash_d_p.tt.common import dense_dtype, gemm_dtype, set_load_layer
from ...upstream.flash_d_p.tt.compressor import TtCompressor, compressor_weights
from ...upstream.flash_d_p.tt.engram_add import build_engram_add
from ...upstream.flash_d_p.tt.indexer import indexer_weights
from ...upstream.flash_d_p.tt.kv import TtWindowKv, attn_in_weights
from ...upstream.flash_d_p.tt.mhc import build_hc
from ...upstream.flash_d_p.tt.norm import build_norm
from ...upstream.flash_d_p.tt.q_a import TtAttnInProj, TtQa
from .attention import Attention, Index
from .block import Engram
from .engram_columns import EngramColumns
from .engram_rows import EngramRows
from .tensors import replica
from .weights import ExpertLayout, load

CUTOFFS = Path(__file__).resolve().parents[2] / "upstream" / "flash" / "configs" / "gate_cutoffs.json"


@dataclass(frozen=True)
class ExpertWeights:
    router: tuple
    routed: tuple
    shared: tuple
    cutoff: float
    scale: float
    layout: ExpertLayout


@dataclass(frozen=True)
class LayerWeights:
    engram: Engram | None
    attn_mix: object
    ffn_mix: object
    attn_norm: object
    ffn_norm: object
    attention: Attention
    experts: ExpertWeights


def load_experts(mesh, ck, cfg, i, cache, layout=None):
    key = f"layers.{i}.ffn."
    cutoff = json.loads(CUTOFFS.read_text())[str(i)]
    scale = cfg.route_scale
    router = load_router_weights(
        mesh,
        {"gate_weight": ck.weight(key + "gate.weight").T.contiguous(), "gate_bias": ck.weight(key + "gate.bias")},
    )
    layout = ExpertLayout() if layout is None else layout
    routed = load(mesh, cache, i, layout=layout)
    if routed[0].shape[1] != routed[1].shape[1]:
        raise ValueError("Gate/Up and Down must bind the same local experts")

    def matrix(n):
        return ck.weight(key + f"shared_experts.w{n}.weight", torch.bfloat16).t().contiguous()

    shared = tuple(
        replica(mesh, t.float()[None, None], ttnn.bfloat8_b) for t in (torch.cat([matrix(1), matrix(3)], 1), matrix(2))
    )
    return ExpertWeights(router, routed, shared, cutoff, scale, layout)


def load_attention(mesh, ck, cfg, i, angles, compression):
    qkv = TtAttnInProj(mesh, attn_in_weights(ck, cfg, i), full_rows=True)
    prescaled = not cfg.is_index_source(i)
    qa = TtQa(
        mesh,
        qkv,
        ck.weight(f"layers.{i}.attn.q_norm.weight", torch.float32),
        cfg.eps,
        gamma_scale=cfg.head_dim**-0.5 if prescaled else 1.0,
        dtype=ttnn.bfloat8_b if prescaled else None,
    )
    kv = TtWindowKv(
        mesh, qkv, ck.weight(f"layers.{i}.attn.kv_norm.weight", torch.float32), cfg.eps, angles, cfg.rope_dim
    )
    table = SimpleNamespace(geo=SimpleNamespace(sp=1, tp=1, n=1), blocks_on=False, region_on=False, window_rows=128)
    proj = TtWindowAttention(mesh, cfg, attention_weights(ck, i), angles, table)
    if not (proj.sp32 and proj.stock and proj.ckc.fp32_dest_acc_en):
        raise ValueError("DP32 needs local full-head projections and FP32 accumulation")
    proj.keep_rows = True
    proj.q_prescaled = prescaled
    compress = None
    if cfg.is_kv_source(i):
        compress = TtCompressor(mesh, compressor_weights(ck, i), cfg, cfg.ratio(i), compression, table, full_rows=True)
        compress.layer = i
    index = None
    if cfg.is_index_source(i):
        weights = indexer_weights(ck, i)
        w = weights["wq_b"].t().contiguous()
        wq_b = replica(mesh, w[None, None], dense_dtype(w, "indexer.wq_b"))
        w = weights["weights_proj"].t().float() * (cfg.index_dim * cfg.index_heads) ** -0.5
        wproj = replica(mesh, w[None, None], ttnn.bfloat16)
        index = Index(mesh, cfg, i, angles, wq_b, wproj)
    return Attention(mesh, cfg, i, angles, qa, kv, proj, compress, index)


def load_engram(mesh, ck, cfg, i, hasher, columns):
    table = None
    if columns is not None:
        if gemm_dtype() != ttnn.bfloat8_b:
            raise ValueError("Engram column tables require a BFP8_B projection input")
        staging = columns
    else:
        table = EngramTable(ck, i)
        staging = EngramRows(mesh, hasher, table, i, 24) if gemm_dtype() == ttnn.bfloat8_b else None
    w = ck.weight(f"layers.{i}.engram.wkv.weight").t().contiguous()
    weight = replica(mesh, w[None, None], dense_dtype(w, "engram.wkv"))
    add = build_engram_add(mesh, ck, cfg, i, own_rows=True)
    return Engram(mesh, i, hasher, columns, table, staging, weight, add)


class Dp32Weights(ModelWeights):
    """Resident parameters of one standalone DP32 instance, shared by all graph bindings."""

    def __init__(self, layout):
        super().__init__()
        self.layout = layout if layout is not None else ExpertLayout()

    def experts(self, layer):
        return self.layers[layer].experts

    def load_layer(self, mesh, ck, cfg, i, workspace, cache, hasher, engram_cache):
        set_load_layer(i)
        engram = None
        if cfg.is_engram(i):
            columns = (
                EngramColumns(mesh, workspace.ranks, hasher, i, engram_cache) if engram_cache is not None else None
            )
            engram = load_engram(mesh, ck, cfg, i, hasher, columns)
            self.engram[i] = engram
        ratio = cfg.ratio(i)
        layer = LayerWeights(
            engram,
            build_hc(mesh, ck, cfg, i, "attn_hc", rows=True),
            build_hc(mesh, ck, cfg, i, "ffn_hc", rows=True),
            build_norm(mesh, ck, cfg, i, "attn_norm", rows=True),
            build_norm(mesh, ck, cfg, i, "ffn_norm", gather=False, rows=True),
            load_attention(mesh, ck, cfg, i, workspace.angles[int(bool(ratio))], workspace.angles[ratio]),
            load_experts(mesh, ck, cfg, i, cache, self.layout),
        )
        self.register(i, layer)
