# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate an AC4K runtime spec for the server's RUNTIME_MODEL_SPEC_JSON_PATH.

Run from tt-metal with python -m models.demos.blackhole.deepseek_v41_flash_ac4k.tools.runtime_spec
--release-batch 4, 8 or 16 --catalog /path/to/model_spec.json. Without a batch, use the bundled B16 256K asset.
"""

import argparse
import json
import os
from pathlib import Path

from models.demos.blackhole.deepseek_v41_flash_ac4k.config import (
    FABRICS,
    PREFILL_ENV,
    PROFILES,
    VERIFY_BATCHES,
    VERIFY_UNUSED_COPY_FLAGS,
)
from models.demos.blackhole.deepseek_v41_flash_ac4k.config import profile as resolve_profile
from models.demos.blackhole.deepseek_v41_flash_ac4k.galaxy_topology import TWO_ROW_TP8_UMD_IDS

BUNDLE = Path(__file__).resolve().parents[1]
FLASH = BUNDLE / "upstream" / "flash"
ASSETS = FLASH / "assets"
PREFILL_SPEC = BUNDLE / "upstream" / "flash_d_p" / "bringup" / "ledgers" / "galaxy_8x4-full" / "spec_p7pfab_4x8.yaml"


def _source_spec(assets, catalog, batch, *, sp4_prefill):
    if batch is None:
        if sp4_prefill:
            raise ValueError("sp4-prefill requires a P-only --release-batch profile")
        if catalog is not None:
            raise ValueError("--catalog requires --release-batch")
        return json.loads((assets / "runtime_spec_b16_k5_262144_vision.json").read_text()), False
    if batch not in VERIFY_BATCHES:
        raise ValueError("AC4K supports B=4, B=8 and B=16")
    if catalog is None:
        catalog = Path(os.environ.get("MODEL_SPECS_JSON_PATH", "/home/container_app_user/model_specs/model_spec.json"))
    entries = json.loads(catalog.read_text())["model_specs"]["deepseek-ai/DeepSeek-V4.1-Flash"]["BLACKHOLE_GALAXY"][
        "vLLM"
    ]
    key = f"deepseek_v41_flash_b{batch}_1m"
    # The rel9.2 catalog ships P-only profiles. Earlier releases have unsuffixed entries.
    if f"{key}_pone_pb" in entries:
        return {"runtime_model_spec": entries[f"{key}_pone_pb"]}, True
    if sp4_prefill:
        raise ValueError(f"sp4-prefill requires {key}_pone_pb from a P-only catalog")
    return {"runtime_model_spec": entries[key]}, False


def _restore_chunked_prefill(model, tt_overrides):
    """Undo the P-only scheduler and memory settings on a 1M catalog entry."""
    device = model["device_model_spec"]
    args = device["vllm_args"]
    # P's slot fits 204 chunks of 5120 tokens, capping its context at 1044480. The decode
    # model's 512-token chunks fit the full context with the rel7 wave budget.
    device["max_context"] = 1_048_576
    args.update(
        max_model_len=str(device["max_context"]),
        max_num_batched_tokens="32768",
        long_prefill_token_threshold=4096,
    )
    tt_overrides.update(num_command_queues=1, l1_small_size=20480)
    # Drop the P backend's private settings (including its 1D ring) and its
    # single-slot scheduling policy. Keep release decode and APC parameters.
    p_only = ("DSV41_PONE_", "PONE_", "P7_P_", "P_VIS", "DS41_", "BRINGUP_", "TT_PREFILL_RR_", "TT_PREFILL_STEP_")
    for env in (model["env_vars"], device["env_vars"]):
        for key in tuple(env):
            if key.startswith(p_only):
                del env[key]
        env.update(
            MAX_MODEL_LENGTH=args["max_model_len"],
            TT_NUM_COMMAND_QUEUES="1",
            DSV41_PONE="0",
            DSV41_PONE_APC="0",
            TT_PREFILL_PREBIND="0",
            TT_PREFILL_PREUNPARK="0",
            TT_PREFILL_RETRY_PIN="0",
            DSV41_ADMIT_PREBIND_PARK="0",
            DSV41_IDLE_POS_NEG="1",
            DSV41_PREFILL_ROW_AWARE="1",
            TT_PREFILL_ROW_AWARE="1",
            DSV41_ROW_MATCH_K="8",
            DSV41_PROTECT_PARTIAL="1",
            DSV41_CONT_FIRST="1",
            DSV41_SLIVER_EXTEND="1",
            DSV41_PIECE_LAG="1",
        )


def _select_model(spec, batch):
    model = spec["runtime_model_spec"]
    device = model["device_model_spec"]
    args = device["vllm_args"]
    if device["max_concurrency"] != batch or int(args["max_num_seqs"]) != batch:
        raise ValueError(f"Catalog capacity does not match B={batch}")
    name = f"dsv41-ac4k-b{batch}"
    model["impl"].update(
        impl_name=name,
        impl_id=name.replace("-", "_"),
        code_path=f"models/demos/blackhole/{BUNDLE.name}",
    )
    model["model_id"] = f"id_{name}_{model['model_name']}_{model['device_type'].lower()}"
    device["default_impl"] = False
    # The release notes describe ring-40 MoE and in-column replicas.
    for key in ("pone", "opt", "rel8"):
        model.get("metadata", {}).pop(key, None)
    for options in (model.get("cli_args"), spec.get("runtime_config")):
        if options:
            options["impl"] = name
    # Discovery starts from the AC4K entry point, including when only this bundle is installed.
    args["hf_config_path"] = str(FLASH / "vllm_config")
    arch = json.loads((BUNDLE / "vllm_metadata.json").read_text())["arch"]
    overrides = json.loads(args.get("hf-overrides", "{}"))
    overrides["architectures"] = [f"TT{arch}"]
    args["hf-overrides"] = json.dumps(overrides)


def build_spec(assets=ASSETS, *, catalog=None, release_batch=None, profile="ep4", verify=False):
    """Derive one independent AC4K service instance without editing the release catalog."""
    selected = resolve_profile(profile)
    spec, from_p_only = _source_spec(assets, catalog, release_batch, sp4_prefill=selected.sp4_prefill)
    _select_model(spec, release_batch if release_batch is not None else 16)
    model = spec["runtime_model_spec"]
    device = model["device_model_spec"]
    args = device["vllm_args"]
    additional = json.loads(args["additional_config"])
    if verify:
        if not selected.ep4:
            raise ValueError("Ac4kVerify requires the ep4 profile")
        args["speculative_config"] = json.dumps(
            {"method": "custom_class", "model": "vllm_tt_plugin.model_owned_drafter", "num_speculative_tokens": 5}
        )
    tt_overrides = {
        "fabric_config": FABRICS[selected.fabric],
        "physical_device_ids": [chip for group in TWO_ROW_TP8_UMD_IDS for chip in group],
    }
    if selected.adaptive_prefill and verify:
        # The combined service captures the 512-token APC grid after Verify,
        # Draft and vision. All capacities use the same TP8 projections,
        # leaving room for more trace keys with the smaller B4/B8 KV pools.
        tt_overrides["trace_region_size"] = 1_800_000_000 if release_batch in (4, 8) else 1_490_000_000
    if from_p_only and not selected.sp4_prefill:
        _restore_chunked_prefill(model, tt_overrides)
    for config in (model["override_tt_config"], device["override_tt_config"], additional["tt"]):
        config.update(tt_overrides)
    args["additional_config"] = json.dumps(additional)
    for env in (model["env_vars"], device["env_vars"]):
        env["DSV41_AC4K_PROFILE"] = profile
        # The release's replica tables describe a different expert placement.
        env.pop("DSV41_MOE_RC_TABLE", None)
        if env.get("DSV41_ENGRAM_NATIVE") == "1":
            # Use the local C source on images without the matching AC4K library.
            env.setdefault("DSV41_ENGRAM_NATIVE_JIT", "1")
        env["EXTRA_MODELS_DIR"] = str(BUNDLE.parent)
        # Keep the official weights and the AC4K expert layout in separate caches.
        for key in ("DSV41_WEIGHT_CACHE", "DSV41_UNIFIED_CACHE"):
            if env.get(key) not in (None, "", "0"):
                env[key] = str(Path(env[key]) / "dsv41-ac4k")
        if release_batch is None:
            env["DSV41_MHC_PRE24"] = "1"
        # Hop-count based 1D pushes and in-column replicas require the release placement.
        env.update(DSV41_FUSE_TAIL="0", DSV41_IDX_CS_PUSH="0")
        # The AC4K runner retains its own draft and acceptance protocol.
        for key in ("DSV41_AF_MINBYTE", "DSV41_AF_MINBYTE_FUSED", "DSV41_MOE_RC", "DSV41_SPEC2_SAMPLED"):
            if key in env:
                env[key] = "0"
        if selected.sp4_prefill:
            if env.get("DSV41_PONE") != "1":
                raise ValueError("sp4-prefill requires the release's DSV41_PONE=1 driver")
            # rel11 B8 adds a 3072-row final graph. SP4 supports only 1024 and 5120.
            env.pop("DSV41_RFP2_FINAL_SIZES", None)
            env.update(PREFILL_ENV)
            env["BRINGUP_SPEC"] = str(PREFILL_SPEC)
            if selected.adaptive_prefill:
                # The context placement policy counts earlier admissions in
                # this step, so short requests can use distinct TP8 groups.
                # Keep APC hits reserved until placement. A decode-time
                # prebind removes the reservation before the slot is live,
                # letting a cold peer in the same step claim the hit's user.
                env.update(
                    DSV41_PONE_STEP_USERS="4",
                    TT_PREFILL_STEP_REQUESTS="4",
                    DSV41_PREFILL_UP="1",
                    DSV41_PONE_PLACEMENT="ctx",
                    TT_PREFILL_PREBIND="0",
                )
                if verify:
                    # The scheduler counts only visible partials. With
                    # multiple admissions FIFO keeps the current SP4 owner
                    # visible. Short prompts that fit still share a step.
                    env.update(
                        DSV41_PONE_MAX_PARTIAL="1",
                        TT_PREFILL_STEP_PICK="fifo",
                        DSV41_TRACE_REGION=str(tt_overrides["trace_region_size"]),
                    )
        if selected.ep4:
            env.update(DSV41_PF_MOE_PAD="1", MOE_COMPUTE_RING="")
        if verify:
            env.update(dict.fromkeys(VERIFY_UNUSED_COPY_FLAGS, "0"))
            # Bind both proposal lengths to one full-capacity forward trace.
            env.update(
                DSV41_AC4K_VERIFY="1",
                DSV41_LAZY_DRAFT="1",
                DSV41_SPLIT_TAIL="1",
                DSV41_VLLM_SPEC_ADAPT="1",
                DSV41_VLLM_SPEC_KS="3,5",
                DSV41_SPEC_MAX_CTX=str(args["max_model_len"]),
                DSV41_LOAD_TRACES="0",
                DSV41_EMBED_SHARD="0",
                DSV41_IDX_KEY_SHARD="all",
                DSV41_SHARED_EXPERT_TP="1",
                DSV41_POOL_DTYPE="fp8",
                DSV41_FP8_SERVING="1",
                DSV41_PF_PAGED_FP8="1",
                # Bound the dense prefill SDPA buffers beside the resident Verify
                # workspace. This tiles independent queries, leaving K/V chunks intact.
                DSV41_PFA_QC="64",
                DSV41_RING_ROWS="288",
                MOE_COMPUTE_BFP8_WEIGHTS="0",
            )
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--assets", type=Path, default=ASSETS, help="Directory containing the B16 256K runtime spec.")
    source.add_argument("--release-batch", type=int, choices=VERIFY_BATCHES, help="Inherit the release's 1M profile.")
    parser.add_argument("--catalog", type=Path, help="Path to the server's model_spec.json.")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="ep4", help="AC4K execution profile.")
    parser.add_argument("--ac4k-verify", action="store_true", help="Shared-weight EP4 Verify with K=3/5.")
    args = parser.parse_args()
    print(
        json.dumps(
            build_spec(
                args.assets,
                catalog=args.catalog,
                release_batch=args.release_batch,
                profile=args.profile,
                verify=args.ac4k_verify,
            ),
            indent=4,
        )
    )
