# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read the three MTP stages once during ModelWeights initialization."""

import os
from concurrent.futures import ThreadPoolExecutor

import torch

from ..galaxy_topology import ep4_etp8_enabled
from ..upstream.flash.tt.ckpt_stamp import ensure_stamp
from ..upstream.flash.tt.loader import _fp8
from ..upstream.flash.tt.moe_weights import (
    HIDDEN,
    INTER,
    WEIGHT_CACHE,
    _fp4_expert,
    _fp8_linear,
    _Shards,
)
from . import N_ROUTED


def mtp_cache_dir(stage):
    ensure_stamp(WEIGHT_CACHE)
    return (
        os.path.join(
            WEIGHT_CACHE,
            f"mtp_{stage}{os.environ.get('MOE_COMPUTE_RING') and '_r' + os.environ['MOE_COMPUTE_RING'] or ''}",
        )
        if WEIGHT_CACHE and WEIGHT_CACHE != "0"
        else None
    )


def _cache_warm(stage):
    d = mtp_cache_dir(stage)
    if ep4_etp8_enabled():
        from ..ops.moe.ep4_weights import ep4_cache_is_warm

        return ep4_cache_is_warm(d, num_experts=N_ROUTED)
    tag = "bfp8" if os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", "0") != "0" else "bfp4"
    return bool(d) and all(
        os.path.exists(os.path.join(d, f))
        for f in (f"moe_w0_w1_{tag}.tensorbin", f"moe_w2_{tag}.tensorbin", f"moe_meta_{tag}.json")
    )


def load_mtp_moe(stage, sh, dtype=torch.bfloat16):
    p = f"mtp.{stage}.ffn."
    warm = _cache_warm(stage)
    w0 = w1 = w2 = None
    if not warm:
        w0, w1 = (torch.zeros(1, N_ROUTED, HIDDEN, INTER, dtype=dtype) for _ in range(2))
        w2 = torch.zeros(1, N_ROUTED, INTER, HIDDEN, dtype=dtype)

        @torch.inference_mode()
        def one(e):
            ep = f"{p}experts.{e}."
            w0[0, e] = _fp4_expert(sh, ep + "w1", dtype)
            w1[0, e] = _fp4_expert(sh, ep + "w3", dtype)
            w2[0, e] = _fp4_expert(sh, ep + "w2", dtype)

        with ThreadPoolExecutor(max_workers=int(os.environ.get("DSV41_LOAD_THREADS", "24"))) as ex:
            list(ex.map(one, range(N_ROUTED)))
    sp = p + "shared_experts."
    return {
        "gate_weight": sh.get(p + "gate.weight").T.contiguous().to(torch.float32),  # [hidden, 128]
        "gate_bias": sh.get(p + "gate.bias").to(torch.float32),
        "w0": w0,
        "w1": w1,
        "w2": w2,
        "cache_dir": mtp_cache_dir(stage),
        "shared": (
            _fp8_linear(sh, sp + "w1", dtype)[None, None],
            _fp8_linear(sh, sp + "w3", dtype)[None, None],
            _fp8_linear(sh, sp + "w2", dtype)[None, None],
        ),
    }


def load_mtp_stage(stage, sh=None, with_moe=True):
    sh = sh or _Shards()
    p = f"mtp.{stage}."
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
    out = {
        "attn": attn,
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
    if with_moe:
        out["moe"] = load_mtp_moe(stage, sh)
    if stage == 0:
        out["main_proj"] = _fp8(sh, p + "main_proj")  # [5120, 15360]
        out["main_norm"] = sh.get(p + "main_norm.weight").float()
    if stage == 2:
        out["norm"] = sh.get(p + "norm.weight").float()
        out["markov_embed"] = sh.get(p + "markov_head.embed.weight")  # [129280, 256] bf16
        out["markov_head"] = sh.get(p + "markov_head.head.weight")  # [129280, 256] bf16
        out["conf"] = sh.get(p + "confidence_head.proj.weight").float()  # [1, 5376]
    return out
