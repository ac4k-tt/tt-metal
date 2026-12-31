# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device and cache configuration for the isolated Prefill adapter."""

import os


class _WeightedPayloadSpec:
    """The spec as the harness reads it for the mesh's device params, with the fabric packet payload one expert row
    of the weighted combine needs (device_params below)."""

    def __init__(self, spec, payload: int):
        self._spec, self._payload = spec, payload

    def hooks(self):
        return object()  # (no device_params: the harness's own reading of the spec)

    def get(self, key, default=None):
        v = self._spec.get(key, default)
        if key == "box.device_params":
            v = dict(v or {})
            v.setdefault("fabric_payload_bytes", self._payload)
            from ..tt.settings import settings

            if settings.get("L1_SMALL") != "spec":  # (P-in-rel7: D's l1_small, P1D)
                v["l1_small_size"] = int(settings.get("L1_SMALL"))
        return v


def device_params(spec):
    """The mesh's device params: the spec's (2D fabric, l1_small), read by the harness, with the fabric packet payload
    at 10880 B (P.8): combine_rf's L1 hand-off in the routed experts' weighted combine sends each expert row (5120
    bf16 = 10240 B) with its 32 B trailer as one packet (the router default is 4352 B; Blackhole max 15232 B; Marko
    Staletovic's V4.1 setting, FLAT_COMBINE_OVERLAP_WORKLOG.md). (tt-metal's pinned-memory limit is no longer set
    here: the routed experts' upload raises it only while it runs, tt/experts.py pinned_upload.)"""
    from models.demos.common.bringup.testing import harness
    from ..tt.weighted_combine import fabric_payload

    # (MOE_BLOCK_SRC=block, MOE_BLOCK_SPLIT_ROWS=on: 6208 B, the block's rows in two packets - weighted_combine.fabric_payload)
    return harness.device_params(_WeightedPayloadSpec(spec, fabric_payload()))


def weight_cache_patterns(spec):
    """F261 (core/weight_cache.py): the files of the run's tt_cache its shared master (paths.tt_cache_shared) holds,
    pulled at run start and pushed after a build: the routed experts' bank-major files and completion markers of the
    run's EXPERTS_IMPL (tt/experts.py expert_cache_prefix: <rows>x<cols>/L<layer>.<impl>.<hash>...). Never the old
    .tensorbin layout (convert it: tools/convert_expert_cache.py), nor another impl's (an A/B's) cache.
    MOE_BLOCK_SRC=main (the default since P.37) also reads its routed weights laid out for its flat plan,
    <prefix>.moe_main.<plan>.{w_gu,w_d}.tensorbin (tt/moe_block_main_adapter.py), ~285 GB on the 8x4: shared too
    (owner 2026-11-07), so another box pulls them instead of rebuilding them from the checkpoint."""
    from ..tt.settings import settings

    impl = settings.get("EXPERTS_IMPL")
    pats = [f"L??.{impl}.*.bm.bin", f"L??.{impl}.*.done.json"]
    if settings.get("MOE_BLOCK_SRC") in ("main", "block"):  # (block: reads main's files when laid out the same)
        pats.append(f"L??.{impl}.*.moe_main.*.tensorbin")
    if settings.get("MOE_BLOCK_SRC") == "block":  # (tt/moe_block_v2_adapter.py: its own layout's files)
        pats.append(f"L??.{impl}.*.moe_blk.*.tensorbin")
    return pats


def batch_settings() -> dict:
    """FIX.29: every switch's value a load would read now, from the environment (a frozen HOST_GLUE snapshot does not
    hide a test's monkeypatch): a batch reloads when a load-time value differs from its model's."""
    from ..tt.settings import settings as _settings

    return {name: _settings._read(name) for name in _settings.table}


def batch_call_settings(env=None) -> tuple:
    """FIX.29: switches the model reads per call, never at load (a test may change them on the batch's model):
    PREFILL_END (tt/attention.prefill_end, read on every chunk). F283 (owner 2026-11-19, one model load a gate):
    DECODER_SKIP off / exact / decode too: its one load-time read (tt/model.py) builds host lists only, and a held
    model takes the run's value through use_decoder_skip (FIX.28; ``batch_call_apply``), so a run setting it shares
    the gate's model. replay128 builds the decoder tail model at load: a load-time value (``env``: the run's
    environment, default this process's)."""
    from ..tt.settings import settings as _settings

    env = os.environ if env is None else env
    skip = env.get(_settings.env_name("DECODER_SKIP"), str(_settings.table["DECODER_SKIP"].default))
    # ENGRAM_DEVICE (P.87) and ENGRAM_HOST_IMPL (C++ host path) are read per chunk: one load serves both values
    # POS_DYNAMIC (MB.2) is read per call too: both paths exist in one load (page copies vs slices)
    # INDEXER_BLOCK_SELECT / _MIN (MB.6, PB.BM: the index top-k by block-max pre-selection, read per indexer call)
    # likewise, refreshed like POS_DYNAMIC
    # INDEXER_BMAX_COMPUTE (MB.8, PB.FBM: the block maxes on the score's compute kernel, read per indexer call)
    # likewise, refreshed like POS_DYNAMIC
    # MM_TUNED160 (MB.9: the 5120 chunk's re-swept matmul configs, tt/mm_configs.py, read per call) likewise,
    # refreshed like POS_DYNAMIC
    return (
        "PREFILL_END",
        "ENGRAM_DEVICE",
        "ENGRAM_HOST_IMPL",
        "POS_DYNAMIC",
        "INDEXER_BLOCK_SELECT",
        "INDEXER_BLOCK_SELECT_MIN",
        "INDEXER_BMAX_COMPUTE",
        "MM_TUNED160",
    ) + (() if skip == "replay128" else ("DECODER_SKIP",))


def batch_call_apply(model) -> None:
    """F283: a held model put to this run's DECODER_SKIP (off / exact / decode: use_decoder_skip, host lists only,
    FIX.28), as a load with that value would have built it; replay128 is never a per-run value (batch_call_settings).
    A test that switches it itself (use_decoder_skip) still does, from the value it finds."""
    from ..tt.settings import settings as _settings

    if (
        _settings.snap is not None
    ):  # MB.2: a call-time switch the load's snapshot froze (DS41-314; MB.6: and the block-select pair)
        _settings.snap["POS_DYNAMIC"] = _settings._read("POS_DYNAMIC")
        _settings.snap["INDEXER_BLOCK_SELECT"] = _settings._read("INDEXER_BLOCK_SELECT")  # MB.6: likewise
        _settings.snap["INDEXER_BLOCK_SELECT_MIN"] = _settings._read("INDEXER_BLOCK_SELECT_MIN")  # MB.6: likewise
        _settings.snap["INDEXER_BMAX_COMPUTE"] = _settings._read("INDEXER_BMAX_COMPUTE")  # MB.8: likewise
        _settings.snap["MM_TUNED160"] = _settings._read("MM_TUNED160")  # MB.9: likewise
    want = _settings.get("DECODER_SKIP")
    have = getattr(model, "skip_mode", None)
    if have is None or want == have or "replay128" in (want, have) or getattr(model, "tail_of", None) is not None:
        return
    model.use_decoder_skip(want)


def settings():
    """Every switch's current value (tt/settings.py): the profile's record."""
    from ..tt.settings import settings as _settings

    return _settings.all()
