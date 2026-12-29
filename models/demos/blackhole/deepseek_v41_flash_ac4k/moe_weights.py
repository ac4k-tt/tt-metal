# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import layer_fmt
from models.demos.blackhole.deepseek_v41_flash.tt.moe_weights import (
    CKPT_DIR,
    HIDDEN,
    INTER,
    NUM_ROUTED,
    _fp4_expert,
    _fp8_linear,
    _Shards,
    _vision_enabled,
    expert_cache_dir,
    quant_cache_suffix,
)

from .galaxy_topology import ep4_etp8_enabled


def load_router_weights(mesh, weights):
    """One eight-bank BF16 projection and one unshifted FP32 ranking row per layer."""
    import ttnn

    from .ops.moe.router_records import prepare_router_weight

    matrix = prepare_router_weight(mesh, weights["gate_weight"].to(torch.bfloat16))
    bias = ttnn.from_torch(
        weights["gate_bias"].float().reshape(1, 1, 1, NUM_ROUTED),
        device=mesh,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.float32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return matrix, bias


def prefill_gate(mesh, cfg, weights, cutoff, packed):
    """Bind the model's packed gate with the Prefill cutoff and optional image bias."""
    import ttnn

    from .ops.moe.prefill_mesh.router import PrefillGate

    if cfg.select_experts_k != 6 or cfg.num_routed_experts != NUM_ROUTED:
        raise ValueError("The EP4 Prefill router requires six choices from 384 experts")
    delta = None
    visual = weights.get("gate_bias_vl")
    if visual is not None:
        delta = ttnn.from_torch(
            (visual.float() - weights["gate_bias"].float()).reshape(1, 1, 1, NUM_ROUTED),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
    return PrefillGate(*packed, cutoff, cfg.routed_scaling_factor, delta)


def _expert_cache_warm(layer_id: int, fmt=None):
    d = expert_cache_dir(layer_id, fmt)
    if ep4_etp8_enabled():
        from .ops.moe.ep4_weights import ep4_cache_is_warm

        return ep4_cache_is_warm(d, fmt)
    tag = (
        ("bfp4" if fmt["bfp4"] else "bfp8")
        if fmt
        else ("bfp8" if os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", "0") != "0" else "bfp4")
    )
    return bool(d) and all(
        os.path.exists(os.path.join(d, f))
        for f in (f"moe_w0_w1_{tag}.tensorbin", f"moe_w2_{tag}.tensorbin", f"moe_meta_{tag}.json")
    )


def load_moe_layer(layer_id: int, dtype=torch.bfloat16, ckpt_dir=CKPT_DIR, experts=None, load_experts=True):
    """Return a dict of host tensors for one MoE layer.

    experts: optional iterable of routed expert ids to load (default: all 384; the rest stay zero) —
    handy for single-expert unit tests. Shapes follow TTMoEDecode with L=1.
    load_experts=False: the routed-expert tensors are not needed (the model already holds the device weights of this layer, tt/dsv41_model.py
    ``Model.reconfigure``): w0/w1/w2 are None and ``cache_dir`` is None, only the gate + shared-expert tensors are read.
    """
    sh = _Shards(ckpt_dir)
    p = f"layers.{layer_id}.ffn."
    warm = (
        experts is None and _expert_cache_warm(layer_id, layer_fmt.fmt(layer_id))
    ) or not load_experts  # packed experts are cached: skip the 384-expert dequant
    if quant_cache_suffix() and experts is None and load_experts and not warm:
        # (DSV41_MOE_QUANT=mse: the d_mse tensors come from the share track's host re-quantizer only - a cold build here
        # would write ttnn's RNE packing under the mse key)
        raise RuntimeError(
            f"DSV41_MOE_QUANT=mse: no d_mse cache for layer {layer_id} at {expert_cache_dir(layer_id, layer_fmt.fmt(layer_id))}"
            " (write it with relpf/pone/share/dmse_requant.py)"
        )
    ids = [] if warm else (list(range(NUM_ROUTED)) if experts is None else list(experts))
    w0 = w1 = w2 = None
    if not warm:
        w0 = torch.zeros(1, NUM_ROUTED, HIDDEN, INTER, dtype=dtype)
        w1 = torch.zeros(1, NUM_ROUTED, HIDDEN, INTER, dtype=dtype)
        w2 = torch.zeros(1, NUM_ROUTED, INTER, HIDDEN, dtype=dtype)

    @torch.inference_mode()
    def one(e):  # The worker thread must enter inference mode before writing the caller's tensors.
        ep = f"{p}experts.{e}."
        w0[0, e] = _fp4_expert(sh, ep + "w1", dtype)
        w1[0, e] = _fp4_expert(sh, ep + "w3", dtype)
        w2[0, e] = _fp4_expert(sh, ep + "w2", dtype)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=int(os.environ.get("DSV41_LOAD_THREADS", "24"))) as ex:
        list(ex.map(one, ids))
    sp = p + "shared_experts."
    shared = {
        NUM_ROUTED: (
            _fp8_linear(sh, sp + "w1", dtype)[None, None],
            _fp8_linear(sh, sp + "w3", dtype)[None, None],
            _fp8_linear(sh, sp + "w2", dtype)[None, None],
        )
    }
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

    return {
        "expert_mapping": moe_place.assignment(layer_id)
        if experts is None
        else None,  # DSV41_MOE_PLACE: chip of every expert (None: sequential)
        "layer_id": layer_id,
        "gate_weight": sh.get(p + "gate.weight").T.contiguous().to(torch.float32),  # [hidden, 384]
        "gate_bias": sh.get(p + "gate.bias").to(torch.float32),  # [384]
        "gate_bias_vl": sh.get(p + "gate.bias_vl").to(torch.float32)
        if _vision_enabled()
        else None,  # [384] selection bias of image tokens
        "fmt": layer_fmt.fmt(
            layer_id
        ),  # DSV41_BFP4_LAYERS / DSV41_BFP4_MAX_LAYER: this layer's expert format (None: the global switches)
        "w0": w0,
        "w1": w1,
        "w2": w2,
        "cache_dir": expert_cache_dir(layer_id, layer_fmt.fmt(layer_id))
        if (experts is None and load_experts)
        else None,
        "shared_w0": {k: v[0] for k, v in shared.items()},
        "shared_w1": {k: v[1] for k, v in shared.items()},
        "shared_w2": {k: v[2] for k, v in shared.items()},
    }
