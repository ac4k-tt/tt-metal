# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Resolve TT plugin capabilities once on first access, before opening the mesh."""

import os
import sys

from loguru import logger

from ..config import VERIFY_BATCHES, VERIFY_KS
from ..prefill import driver as PD
from ..upstream.flash.tt import specso as SO
from ..upstream.flash.tt import vllm_state as VS


def verify_admission(adapter, batch, requested_k):
    """Use the same usable widths for plugin admission and direct model startup."""
    if batch not in VERIFY_BATCHES:
        return (), "Ac4kVerify requires max_num_seqs=4, 8 or 16"
    widths = tuple(k for k in VERIFY_KS if all(n in VERIFY_KS for n in adapter.adaptive_ks(k, batch)))
    if requested_k not in widths:
        return widths, "Ac4kVerify requires three or five draft tokens for every configured width"
    return widths, None


def _interleave_on():
    """The speculative path can interleave too, as its first Verify round seeds the drafter."""
    return os.environ.get("DSV41_VLLM_INTERLEAVE", "1") == "1"


def _apc_on():
    """The prefix cache needs an interleaved prompt, a readable pool and CLI permission."""
    if os.environ.get("DSV41_APC", "0") != "1" or not _interleave_on() or _cli_prefix_caching_off():
        return False
    if _apc_needs_bf16_pool_but_fp8():
        logger.warning(
            "DSV41 prefix caching OFF: DSV41_PF_PAGED=read with DSV41_PF_PAGED_FP8=1 keeps an fp8 KV pool, APC on the paged prefill needs the bf16 pool (drop DSV41_PF_PAGED_FP8=1)"
        )
        return False
    return True


def literal_images():
    """``DSV41_APC_LITERAL=1``: the prefix caches bypass only requests that really have images (not any prompt containing the image token id)"""
    return os.environ.get("DSV41_APC_LITERAL", "0") == "1"


def _apc_paged_on():
    """The plugin consults the model's block index when device paging is active."""
    return _apc_on() and os.environ.get("DSV41_APC_PAGED", "0") == "1"


def _apc_needs_bf16_pool_but_fp8():
    """read mode + fp8 pool (DSV41_PF_PAGED_FP8=1 with DSV41_POOL_DTYPE=fp8): ``read_pool_latents`` (tt/prefix_cache.py) asserts a bf16 pool at the first snapshot, so APC must be off."""
    return (
        os.environ.get("DSV41_FP8_SERVING", "0")
        != "1"  # (an fp8 pool is an APC format with it: snapshots use paged_gather_rows)
        and os.environ.get("DSV41_PF_PAGED", "read") == "read"
        and os.environ.get("DSV41_PF_PAGED_FP8", "0") == "1"
        and os.environ.get("DSV41_POOL_DTYPE", "bf16") == "fp8"
    )


def _cli_prefix_caching_off():
    """True when the server's command line turns vLLM's prefix caching off (``--no-enable-prefix-caching``, ``--enable-prefix-caching=false``): the shipped runtime specs carry DSV41_APC=1 AND
    ``enable-prefix-caching``, so an operator who passes ``--no-enable-prefix-caching`` gets APC off cleanly (no capability, no snapshot store, no host budget, no snapshot cost) instead of snapshots that
    nothing could hit. Same source as ``configured_spec_k``: the loader hands the model no vLLM config, sys.argv survives the engine-core spawn. Later flags win.
    """
    off = False
    argv = list(sys.argv)
    for i, a in enumerate(argv):
        flag, eq, val = a.partition("=")
        flag = flag.replace("_", "-")
        if flag == "--no-enable-prefix-caching":
            off = True
        elif flag == "--enable-prefix-caching":
            nxt = val if eq else (argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "true")
            off = nxt.strip().lower() in ("false", "0", "no", "off")
    return off


def _chunked_prefill_capabilities():
    """``prefill_chunk_alignment`` (the traced chunk, ``DSV41_VLLM_CHUNK`` default 512) and ``max_partial_prefills`` of the plugin's scheduler (see ``model_capabilities``); empty without interleaved
    prefill (the whole-batch path does not split prompts)."""
    if not _interleave_on():
        return {}
    chunk = int(os.environ.get("DSV41_VLLM_CHUNK", "512"))
    if chunk <= 0 or chunk % 128:
        raise ValueError(f"DSV41_VLLM_CHUNK={chunk} must be a positive multiple of 128")
    up = int(os.environ.get("DSV41_PREFILL_UP", "1"))
    cap = int(os.environ.get("DSV41_VLLM_MAX_PARTIAL", str(VS.MESH_ROWS * up - 1)))
    caps = {"prefill_chunk_alignment": chunk, "max_partial_prefills": max(cap, 0)}
    # NO admission window (user decision): the plugin of record starts a prefill step as soon as a request arrives, vLLM's natural step-by-step admission applies. The capability stays at 0 for plugins that
    # read it (``DSV41_PREFILL_ADMIT_MS`` / ``TT_PREFILL_ADMIT_WINDOW_MS`` in the environment can still turn the hold on for experiments).
    caps["prefill_admission_window_ms"] = float(os.environ.get("DSV41_PREFILL_ADMIT_MS", "0"))
    # the first prefill step of an idle engine is capped at one chunk (plugin TTScheduler._schedule_prefill_only): requests that arrive a few ms later share the NEXT step instead of trailing a lone request
    # that took the whole token budget (a 5 s head start at budget 8192); nothing is held. ``DSV41_PREFILL_FIRST_STEP`` overrides (tokens, 0 = no cap).
    caps["prefill_first_step_tokens"] = int(os.environ.get("DSV41_PREFILL_FIRST_STEP", str(chunk)))
    if os.environ.get("DSV41_PF_LOOKAHEAD", "1") == "1":
        # plugin capability prefill_lookahead: every prefill step carries the whole sequence of each request (``prompt_lens`` still marks the end of the piece) and the plugin says which rows END their
        # sequence in the step (``prefill_final``); ``Model.prefill_interleaved`` builds the Engram inputs of the next piece's first window while the device replays the last window of this piece and a
        # step with no final row returns once its windows are enqueued. Image launches too: the vision book only reads ``tokens[:end]`` of a row (lookahead inputs are never built for image prompts).
        caps["prefill_lookahead"] = True
    # pone (DSV41_PONE=1, prefill/driver.py): one P chunk per prefill step, no partial cap, request ids on every call
    if PD.enabled():
        caps.update(PD.plugin_capabilities(chunk))
    if _apc_on():
        # the scheduler rounds vLLM's prefix-cache hits down to the grid of the snapshot policy (a hit the model cannot resume from would make it recompute the whole prompt in one call)
        caps["prefix_cache_hit_policy"] = os.environ.get(
            "DSV41_APC_POLICY", "all" if os.environ.get("DSV41_APC_GRID", "0") not in ("", "0") else "pow2"
        )  # (APC M0': the model snapshots tip / divergence points of the 512 grid, the scheduler may round hits to any multiple of 512)
        if _apc_paged_on():
            caps["prefix_cache_hit_policy"] = (
                "model"  # the scheduler asks the model's block index (vllm_tt_plugin.prefix_hooks)
            )
    return caps


def _resolve_weights_dir(hf_config):
    """Checkpoint directory: DSV41_CKPT, else the config's _name_or_path / MODEL_WEIGHTS_DIR / HF_MODEL when it is a directory."""
    if os.environ.get("DSV41_CKPT"):
        return os.environ["DSV41_CKPT"]
    for cand in (
        os.environ.get("MODEL_WEIGHTS_DIR"),
        os.environ.get("HF_MODEL"),
        getattr(hf_config, "_name_or_path", None),
    ):
        if (
            cand
            and os.path.isdir(os.path.expanduser(cand))
            and os.path.exists(os.path.join(os.path.expanduser(cand), "config.json"))
        ):
            return os.path.expanduser(cand)
    return None


def _sampling_capabilities():
    """Sampling part of the capability dict (from the server's own command line). The in-trace sampler is built unless DSV41_INTRACE_SAMPLE=0: without it ``max_device_top_k = 1``
    makes the plugin sample any request with temperature > 0 on the host (full logits). A speculative launch declares ``supports_sampled_verify`` (the plugin then offers drafts to sampled requests too
    and passes their sampling params on verify calls) unless DSV41_VLLM_SPEC_SAMPLED=0 (greedy-only verify: ``max_device_top_k = 1``).
    """
    sampler = os.environ.get("DSV41_INTRACE_SAMPLE", "1") == "1"
    if not any(a.startswith("--speculative") for a in sys.argv):
        return {} if sampler else {"max_device_top_k": 1}
    if sampler and os.environ.get("DSV41_VLLM_SPEC_SAMPLED", "1") == "1":
        return {"supports_sampled_verify": True}
    return {"max_device_top_k": 1}


def _struct_mask_on():
    return os.environ.get("DSV41_STRUCTURED_SPEC", "0") == "1" or os.environ.get("DSV41_STRUCT_MASK", "0") == "1"


_DEFAULT_BFP8_WEIGHTS = "1"


def _backbone_layers():
    first, _, last = os.environ.get("DSV41_LAYERS", "0-39").partition("-")
    return range(int(first), int(last or first) + 1)


def _validate_prefill_mode():
    from ..galaxy_topology import ac4k_prefill_enabled

    sp4 = ac4k_prefill_enabled()
    if PD.enabled() and not sp4:
        raise ValueError("AC4K requires DSV41_PONE=0 outside the sp4-prefill profile")
    return sp4


def _fabric_capabilities():
    """SP4 Prefill and the fused EP4 backbone both need whole-row packets."""
    from ..config import EP4_PAYLOAD_BYTES
    from ..galaxy_topology import ep4_etp8_enabled
    from ..upstream.flash.tt import layer_fmt

    sp4 = _validate_prefill_mode()
    if not ep4_etp8_enabled():
        return {}
    if not sp4:
        if layer_fmt.mixed_active():
            if not any(layer_fmt.bfp4_layer(layer) for layer in _backbone_layers()):
                return {}
        elif os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", _DEFAULT_BFP8_WEIGHTS) != "0":
            return {}
    import ttnn

    router_config = ttnn.FabricRouterConfig()
    router_config.max_packet_payload_size_bytes = EP4_PAYLOAD_BYTES
    return {"fabric_config": {"router_config": router_config}}


class ModelCapabilities:
    """vLLM may discover multiple models in a process before selecting AC4K."""

    def __get__(self, instance, owner):
        capabilities = {
            "supports_prefix_caching": _apc_on(),
            **_chunked_prefill_capabilities(),
            "supports_chunked_prefill": _interleave_on(),
            "supports_async_decode": False,
            "supports_sample_on_device": True,
            "page_table_unread": True,
            **_sampling_capabilities(),
            "supports_device_penalties": False,
            "supports_verify_grammar_bitmask": _struct_mask_on(),
            "supports_verify_grammar_draft_masks": _struct_mask_on() and SO.specso_on(),
            "supports_spec_decode": True,
            "spec_requirements": ["device_propose"],
            "spec_hidden_handoff": [],
            **_fabric_capabilities(),
        }
        owner.model_capabilities = capabilities
        return capabilities
