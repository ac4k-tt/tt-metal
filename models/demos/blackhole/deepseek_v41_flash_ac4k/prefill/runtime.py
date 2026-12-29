# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""AC4K Prefill construction, trace selection and slot-local window state."""

import os
from dataclasses import replace

import ttnn
from models.demos.common.bringup.testing.contract import gap_feed
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.deepseek_v41_flash_d_p.tt import store_api
from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowGeometry, window_keep
from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import (
    DS41PrefillAdapter,
    DS41PrefillRuntime,
    model_path,
    served_layer_ids,
)
from pf_two_node import p7_memprobe
from pf_two_node.p7_inproc import PInProc

from .sp4_model import Ac4kPrefillModel


class Ac4kPrefillRuntime(DS41PrefillRuntime):
    """The release constructor hard-codes load_model. Select the SP4 model here."""

    trace_partial_prefix = False
    trace_position_tables = False

    def _ptrace_key(self, st, start, run_end, last, sink, d2h, V, ids, dev_ids):
        # A split before the final 3072..3583 rows leaves a padded
        # encoder-only chunk. begin_chunk already selected the decoder
        # skip. Use the release partial-end checks, never a final's key.
        offset = start % 5120
        partial = (
            self.trace_partial_prefix
            and last is False
            and not getattr(self, "keep_last_out", False)
            and self.config.chunk_size == 5120
            and (offset == 0 or self.trace_position_tables)
            and start % 512 == run_end % 512 == 0
            and (512 if offset else 2048) <= run_end - start < 5120
            and os.environ.get("PONE_P_TRACE_END_MASK") == "1"
        )
        key = super()._ptrace_key(st, start, run_end, None if partial else last, sink, d2h, V, ids, dev_ids)
        if key is None:
            return None
        if partial:
            expected = f"zone_p@{offset}" if offset else ("zone_p" if start else "zone_p_cold")
            if key.kind != expected:
                return None
            key = replace(key, kind=key.kind.replace("zone_p", "prefix_p"))
        # Only the 160-row lane uses both the indirect stripe tables and
        # fixed ring copies. Preserve the aligned path, carry mask, store
        # plan, pin, last output and block-select decision as distinct keys.
        if self.trace_position_tables and key.chunk == 5120 and offset:
            key = replace(key, kind=key.kind.replace(f"@{offset}", "@indirect"), ring=-1)
        return key

    def _ptrace_chunk(self, key, st, start, run_end, ids):
        # Traces grow with the model's descriptors. Check only at startup
        # and leave room for the matching finish trace before capturing.
        if self.trace_partial_prefix and self.ptrace_capture and key not in self.ptraces.traces:
            view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.TRACE)
            if view.largest_contiguous_bytes_free_per_bank < 4 * 2**20:
                return False
        return super()._ptrace_chunk(key, st, start, run_end, ids)

    def __init__(self, mesh_device, params):
        chunk, seq = params.chunk_size, params.max_seq_len
        if not params.is_first_rank or not params.is_last_rank or tuple(params.mesh_shape) != tuple(mesh_device.shape):
            raise ValueError("AC4K P requires one rank on the configured mesh")
        if seq % chunk or window_keep() not in ("full", "snapshot128"):
            raise ValueError(f"Unsupported P geometry: {seq=}, {chunk=}, window_keep={window_keep()}")
        self.mesh_device, self.config = mesh_device, params
        self.layer_ids = served_layer_ids(params.first_layer_idx, params.num_layers)
        self.model = Ac4kPrefillModel(
            mesh_device,
            str(model_path()),
            list(self.layer_ids),
            max_seq=seq,
            chunk=chunk,
            lm_head=False,
            weight_cache=params.weight_cache_path,
        )
        if self.model.deep:
            raise ValueError("The P driver needs every layer's whole history")
        self.geo = WindowGeometry(mesh_device, chunk)
        self.gap_feed = gap_feed(self.layer_ids, seq, chunk)
        self._ttnn = ttnn
        self._sink = self._d2h = None
        self._states = {}
        self.ptraces = self._ptrace_ids = None
        self.ptrace_capture = self.last_out_traced = False
        self._kept = {}
        self._kept_bad = set()
        self.last_out_key = None
        self._ptrace_books = {}
        self.ptrace_why = {}
        self._lanes = {}
        self._lane = None


class Ac4kPInProc(PInProc):
    """Own the adapter and install vision before compilation, without changing the registry."""

    def __init__(self, *args, vision_install=None, **kwargs):
        self._vision_install = vision_install
        try:
            super().__init__(*args, **kwargs)
        finally:
            self._vision_install = None

    def carry_restored(self, store, slot, part, h, layers, rows=None):
        windows = self.runtime.state(self.kv, slot).window
        if part == "A" and h:
            # A is restored first, including on an unpark. The slot may
            # have belonged to a longer prompt. Its skipped interval must
            # not cover the new owner's halo, nor expose an absent B halo.
            for cache in windows.values():
                cache.skip(0, h)
        loaded = super().carry_restored(store, slot, part, h, layers, rows)
        # This request owns the prefix on the restored layers. Leaving
        # [0, h-128) marked missing would mask a later cold request when
        # it crosses the same position. Unrestored layers remain skipped.
        for layer in layers:
            windows[layer].computed(0, h)
        return loaded

    def _build(self, mesh_device, nslot, max_seq, n_layers):
        shape = tuple(mesh_device.shape)
        adapter = DS41PrefillAdapter()
        hf = adapter.load_hf_config()
        hf.max_seq_len = max_seq
        params = PrefillRunParams(
            mesh_shape=shape,
            num_layers=n_layers,
            first_layer_idx=0,
            is_first_rank=True,
            is_last_rank=True,
            max_seq_len=max_seq,
            chunk_size=self.chunk,
            num_users=nslot,
            capacity_factor=8,
            num_links=2,
            gate_mode_name=adapter.default_gate_mode,
            kv_only_last_layer=True,
            weight_cache_path=adapter.weight_cache_path(shape),
        )
        self._adapter, self._params, self._hf = adapter, params, hf
        stages = {"before": p7_memprobe.dram(mesh_device)}
        runtime = Ac4kPrefillRuntime(mesh_device, params)
        if self._vision_install is not None:
            runtime.vision = self._vision_install(runtime)
        stages["after_runtime_weights"] = p7_memprobe.dram(mesh_device)
        kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
        stages["after_kv_slots"] = p7_memprobe.dram(mesh_device)
        with store_api.paused():
            runtime.compile(kv)
        stages["after_compile"] = p7_memprobe.dram(mesh_device)
        self.mem_stages = stages
        self.log(f"P7 P memory stages {p7_memprobe.dumps(stages)}")
        if os.environ.get("P7_MEMPROBE") == "1":
            self.mem_breakdown = p7_memprobe.breakdown({"runtime": runtime, "kv": kv})
            self.log(f"P7 P memory breakdown {p7_memprobe.dumps(self.mem_breakdown)}")
        return runtime, kv
