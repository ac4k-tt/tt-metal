# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.blackhole.deepseek_v41_flash.tt.loader import _fp8, layer_meta, rope_freqs
from models.demos.blackhole.deepseek_v41_flash.tt.moe_weights import _Shards

from .moe_weights import load_moe_layer


def load_layer(
    layer_id: int, with_moe: bool = True, max_seq_len: int = 256, with_indexer: bool = False, load_experts: bool = True
):
    sh = _Shards()
    p = f"layers.{layer_id}."
    meta = layer_meta(layer_id)
    attn = {
        "wq_a": _fp8(sh, p + "attn.wq_a"),
        "q_norm": sh.get(p + "attn.q_norm.weight").float(),
        "wq_b": _fp8(sh, p + "attn.wq_b"),
        "wkv": _fp8(sh, p + "attn.wkv"),
        "kv_norm": sh.get(p + "attn.kv_norm.weight").float(),
        "wo_a": _fp8(sh, p + "attn.wo_a"),
        "wo_b": _fp8(sh, p + "attn.wo_b"),
        "attn_sink": sh.get(p + "attn.attn_sink").float(),
    }
    comp = None
    if meta["is_kv_source"]:
        comp = {
            "wkv": sh.get(p + "attn.compressor.wkv.weight").float(),
            "norm": sh.get(p + "attn.compressor.norm.weight").float(),
        }
        if meta["ratio"] > 1:
            comp["wgate"] = sh.get(p + "attn.compressor.wgate.weight").float()
    out = {
        "meta": meta,
        "attn": attn,
        "compressor": comp,
        "freqs_cis": rope_freqs(layer_id, max_seq_len),
        "norms": {
            "attn_norm": sh.get(p + "attn_norm.weight").float(),
            "ffn_norm": sh.get(p + "ffn_norm.weight").float(),
        },
        "mhc": {
            n: (
                sh.get(p + f"hc_{n}_fn").float(),
                sh.get(p + f"hc_{n}_base").float(),
                sh.get(p + f"hc_{n}_scale").float(),
            )
            for n in ("attn", "ffn")
        },
    }
    if with_indexer and layer_id in meta["args"].index_source_layers and layer_id < meta["args"].n_layers:
        ip = p + "attn.indexer."
        out["indexer"] = {
            "wq_b": _fp8(sh, ip + "wq_b"),
            "weights_proj": sh.get(ip + "weights_proj.weight").to(torch.bfloat16),
        }
        args = meta["args"]
        candidate_source = getattr(args, "candidate_source_layer", -1)
        if 0 <= candidate_source <= layer_id:
            out["indexer"]["candidates"] = (
                layer_id == candidate_source,
                args.candidate_block_size,
                args.candidate_topk_blocks,
            )
        if meta["is_kv_source"]:  # index-key owners
            out["indexer"].update(wk=sh.get(ip + "wk.weight").float(), k_norm=sh.get(ip + "k_norm.weight").float())
    if with_moe:
        out["moe"] = load_moe_layer(layer_id, load_experts=load_experts)
    return out
