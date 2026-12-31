# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""AC4K Prefill construction, trace selection and slot-local window state."""

import os
from contextlib import contextmanager
from dataclasses import replace

import torch

import ttnn

from ..upstream.flash_d_p.tt import resume, store_api
from ..upstream.flash_d_p.tt.attention import window_keep
from ..upstream.flash_d_p.tt.runners.adapter import (
    DS41KvCaches,
    DS41PrefillRuntime,
    bringup_spec,
    model_path,
)
from ..upstream.flash_d_p.tt.runners.kv_contract import DS41ContractKV
from .payload import natural_ids
from .sp4_model import Ac4kPrefillModel


class Ac4kPrefillRuntime(DS41PrefillRuntime):
    """Bind SP4 weights while sharing the trace and cache lifecycle across chunk sizes."""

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
        self._ids_from_request = os.environ.get("PONE_IDS_CALLER", "1") == "1"
        self._verify_ids = int(os.environ.get("P_IDS_VERIFY", "0"))
        super().__init__(mesh_device=mesh_device, model_factory=self._load_model, params=params)

    def _host_ids(self, inp, start, end, req_ids=None):
        """Use the caller's IDs without storing the current request on the runtime."""
        if not self._ids_from_request or req_ids is None or not start < end <= len(req_ids):
            return super()._host_ids(inp, start, end)
        ids = torch.from_numpy(natural_ids(req_ids, start, end, int(self.config.chunk_size)))
        if self._verify_ids > 0:
            self._verify_ids -= 1
            device = super()._host_ids(inp, start, end)
            if not torch.equal(device, ids):
                self._ids_from_request = False
                return device
        return ids

    def _load_model(self, mesh_device, params):
        model = Ac4kPrefillModel(
            mesh_device,
            str(model_path()),
            list(self.layer_ids),
            max_seq=params.max_seq_len,
            chunk=params.chunk_size,
            lm_head=False,
            weight_cache=params.weight_cache_path,
        )
        if model.deep:
            raise ValueError("The P driver needs every layer's whole history")
        return model


class PrefillSession:
    """Own one SP4 runtime. Each chunk size has its own slot slabs and borrows the same weights."""

    def __init__(self, mesh_device, *, nslot, max_seq, n_layers, vision_install=None):
        from models.demos.common.prefill.adapter import PrefillRunParams

        from ..upstream.flash_d_p.tt.experts import expert_cache_dir
        from ..upstream.flash_d_p.tt.model import multi_size_sizes

        spec = bringup_spec()
        spec.data["target"]["seq"] = int(max_seq)
        self.chunk = int(spec.get("target.chunk"))
        self.sp = int(mesh_device.shape[0])
        params = PrefillRunParams(
            mesh_shape=tuple(mesh_device.shape),
            num_layers=n_layers,
            first_layer_idx=0,
            is_first_rank=True,
            is_last_rank=True,
            max_seq_len=max_seq,
            chunk_size=self.chunk,
            num_users=nslot,
            capacity_factor=8,
            num_links=2,
            gate_mode_name="DEVICE_FP32",
            kv_only_last_layer=True,
            weight_cache_path=expert_cache_dir(spec),
        )
        self.runtime = Ac4kPrefillRuntime(mesh_device, params)
        if vision_install is not None:
            self.runtime.vision = vision_install(self.runtime)
        self.model = self.runtime.model
        self.kvs = {}
        for size in multi_size_sizes(self.chunk) or (self.chunk,):
            if size != self.chunk:
                self.runtime.add_size(size)
            layers = self.runtime.layer_ids
            contract = DS41ContractKV(mesh_device, self.model.cfg, layers, max_seq=max_seq, chunk=size, num_users=nslot)
            kv = DS41KvCaches(contract=contract, layer_ids=layers, by_config=dict(contract.by_config))
            with store_api.paused():
                self.runtime.compile(kv, chunk_size=size)
            self.kvs[size] = kv
        self.kv = self.kvs[self.chunk]

    @contextmanager
    def as_size(self, size):
        if size is None or size == self.chunk:
            yield self
            return
        kv = self.kvs[size]
        saved = self.chunk, self.kv, self.model
        with self.runtime.as_size(size):
            self.chunk, self.kv, self.model = size, kv, self.runtime.model
            try:
                yield self
            finally:
                self.chunk, self.kv, self.model = saved

    def seed_history(self, slot, tokens, h, image_spans=None, sentinel=None):
        return resume.seed_history(self.runtime.state(self.kv, slot), tokens, int(h), image_spans, sentinel)

    def put_carry(self, store, layer, rows, end):
        return store.put_carry(int(layer), rows, int(end), order="natural")

    def carry_restored(self, store, slot, part, h, layers, rows=None):
        windows = self.runtime.state(self.kv, slot).window
        if part == "A" and h:
            # A is restored first, including on an unpark. The slot may
            # have belonged to a longer prompt. Its skipped interval must
            # not cover the new owner's halo, nor expose an absent B halo.
            for cache in windows.values():
                cache.skip(0, h)
        loaded = store_api.load_window_carry(windows, layers, int(h), store, rows=rows)
        # This request owns the prefix on the restored layers. Leaving
        # [0, h-128) marked missing would mask a later cold request when
        # it crosses the same position. Unrestored layers remain skipped.
        for layer in layers:
            windows[layer].computed(0, h)
        return loaded
