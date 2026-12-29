# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Assemble the v0.28.2 P-only backend with a private AC4K runtime and EP4 provider.

The release pone_wire.build_backend fixes both the provider and in-process runtime.
Use the same store, tail, trace and APC implementations for standalone and shared P.
"""

import os
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import p_store, p_tail, p_views, pone_driver, pone_wire

from ..config import profile


class _AdaptiveBackend(pone_wire.PoneBackend):
    """Warm the distinct APC, split-prefix and final P trace paths."""

    # The P trace key includes start % 5120 and start % 192. Representatives
    # repeat every 15360 positions. Keep restored and split-tail requests
    # separate because their decoder carry and window signatures differ.
    _RESTORED = (12800, 7680, 6656)
    _SPLIT = (4096, 14336, 8704)
    # The main-lane ring has 192 rows. 5120-aligned starts already use
    # one dynamic ring write, all other starts keep the release ring key.
    # A split at s is reachable only when (s % 5120) + 3328 > 5120.
    _GRID_SPLIT = tuple(s for s in range(512, 15360, 512) if s % 5120 + 3328 > 5120)
    _GRID_RESTORE = tuple(s for s in range(512, 15360, 512) if s == 5120 or s % 5120)
    _extra_finals = True
    _restore_grid = False
    _split_grid = False
    _position_tables = False
    _warming_hits = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._window_transfer = None
        self._restore_grid = self.m.workspace.verify
        self._split_grid = self._restore_grid
        self.p.runtime.trace_partial_prefix = self._restore_grid
        self._position_tables = self._restore_grid and self._indirect_positions()
        self._finish_keys = {}

    def _indirect_positions(self):
        """Require device positions for the window, stripes, snapshots and paged writes."""
        from models.demos.blackhole.deepseek_v41_flash.tt import p_apc
        from models.demos.deepseek_v41_flash_d_p.tt import attention, indirect, store_api
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

        flags = (
            "PONE_P_IND_FABRIC",
            "PONE_P_IND_CARRY",
            "PONE_STORE_IDS_DATA",
            "PONE_P_TRACE_RING_CARRY",
            "PONE_P_TRACE_PIN",
            "PONE_P_TRACE_END_MASK",
        )
        rt = self.p.runtime
        if not (
            self.csize == 5120
            and rt.geo.n == 32
            and tuple(rt.layer_ids) == tuple(range(40))
            and self.R == p_apc.zone_tokens() == 3072
            and all(os.environ.get(name) == "1" for name in flags)
            and os.environ.get("PONE_STORE_KEY_IDS") == "refresh"
            and os.environ.get("PONE_P_TRACE_STORE_KEY", "1") != "0"
            and os.environ.get("PONE_P_TRACE_WIN_KEY", "1") != "0"
            and settings.get("ATTN_FUSE") == "on"
            and settings.get("WINDOW_KV_FORMAT") == "bf16_tiles"
            and settings.get("WINDOW_KV_KEEP") == "snapshot128"
            and indirect.on()
            and attention.ring_carry_fixed_on()
            and store_api.mode() == "paged"
            and store_api.p_slabs_off()
        ):
            return False
        state = self._state_of(0, self.csize)
        return all(w.ring is not None for w in state.window.values()) and all(
            cache is None or cache.off
            for holder in state.compress.values()
            for cache in (getattr(holder, "ckv", None), getattr(holder, "index_k", None))
        )

    def carries(self, u, r, n=None, layers=None):
        # A park still uses the store's subset and explicitly supplied end.
        if n is None and layers is None and self.m.workspace.verify and self._final_carry is None:
            from .cache import handoff

            if handoff(self, r):
                return
        return super().carries(u, r, n, layers)

    def _trace_b_requests(self):
        sizes = super()._trace_b_requests()
        if not self._extra_finals:
            return sizes
        sizes += tuple(start + tail for start in self._SPLIT for tail in (3072, 3328))
        if self._split_grid:
            sizes += tuple(s + 3328 for s in self._GRID_SPLIT)
        return tuple(dict.fromkeys(sizes))

    def _lane_hits(self):
        hits = super()._lane_hits()
        if not hits or not self._extra_finals:
            return hits
        limit = self.p.runtime.config.max_seq_len
        hits = hits + [
            (start, start + tail)
            for start in self._RESTORED
            for tail in (2048, 2304)
            if start + tail <= limit and self._request_size(start, start + tail) == self.csize
        ]
        if self._restore_grid:
            # 2304 arms the tip pin. Preserve the exact store, carry,
            # valid-end and slot checks for every new capture.
            hits += [
                (s, s + 2304)
                for s in self._GRID_RESTORE
                if s + 2304 <= limit and self._request_size(s, s + 2304) == self.csize
            ]
        if self._position_tables:
            # First and continued splits, followed by both pin choices
            # with a live carry. The third start is on a stripe boundary.
            hits += [
                (h, h + length)
                for length in (5888, 11008, 15104, 14848)
                for h in (5120, 5632, 7680)
                if h + length <= limit and self._request_size(h, h + length) == self.csize
            ]
        return list(dict.fromkeys(hits))

    def _warm_lane_hits(self, user, halos):
        self._warming_hits = self._position_tables
        try:
            return super()._warm_lane_hits(user, halos)
        finally:
            self._warming_hits = False

    def carry_restored(self, user, part, h, layers, rows=None):
        if self._warming_hits and part == "B":
            from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged

            # Only a synthetic hit inside the decoder zone has a B halo.
            # Actual requests always follow the APC's restore decision.
            if h <= apc_paged.zone_start(self.req[int(user)].total, self.R, 512):
                return
        return super().carry_restored(user, part, h, layers, rows)

    def _tail_finish(self, rt, r):
        # The tail binds position and user through device buffers. Its
        # output tensors and the kept last layer are persistent per size.
        # Use one finish key without aliasing body traces or their books.
        if self._position_tables and self.tail.trace and rt.last_out_traced:
            key = rt.last_out_key
            if key in rt.ptraces.traces and key.chunk == self.tail.chunk and rt._kept.get(key.chunk) is rt.last_out:
                first = self._finish_keys.get(key.chunk)
                if first is not None:
                    view = SimpleNamespace(
                        ptraces=rt.ptraces, last_out=rt.last_out, last_out_traced=True, last_out_key=first
                    )
                    return super()._tail_finish(view, r)
                result = super()._tail_finish(rt, r)
                if replace(key, kind=key.kind + "+fin") in rt.ptraces.traces:
                    self._finish_keys[key.chunk] = key
                return result
        return super()._tail_finish(rt, r)

    def capture_traces(self, user):
        # All 79 P captures used 95,818,752 bytes/bank on the 40-layer
        # release mesh. Check after the other graphs have taken their space.
        view = ttnn.get_memory_view(self.md, ttnn.BufferType.TRACE)
        available = view.largest_contiguous_bytes_free_per_bank
        self._extra_finals = available >= 92 * 2**20
        # Prioritize restored APC tips before widening the split-tail
        # set. The per-capture guard handles small changes in trace size.
        self._restore_grid = self._restore_grid and available >= 122 * 2**20
        self._split_grid = self._split_grid and available >= 158 * 2**20
        self.p.runtime.trace_partial_prefix = self._restore_grid
        self._position_tables = self._position_tables and self._restore_grid
        self.p.runtime.trace_position_tables = self._position_tables
        if not self._extra_finals:
            self.log("AC4K Prefill: less than 92 MiB/bank left for P traces, using the original capture plan")
        return super().capture_traces(user)


class Ac4kWeightProvider(p_tail.Rel7Weights):
    """Serve EP4 and resident dense weights to the v0.28.2 P layers."""

    def dense_views(self, model, layer):
        return self.m.weights.dense_views(model, layer)

    def experts(self, layer):
        return self.m.prefill_expert_weights(int(layer))


@contextmanager
def _compile_sources(resume):
    """Use the release compile-time slabs until the store views are ready."""
    if not resume:
        yield
        return
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    sources = {"DS41_HISTORY_SRC": "slab", "DS41_INDEX_K_SOURCE": "served"}
    saved = {key: os.environ.get(key) for key in sources}
    try:
        os.environ.update(sources)
        settings.refresh()
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        settings.refresh()


def _attach_views(store, p, sizes, max_seq, users, *, direct):
    from models.demos.deepseek_v41_flash_d_p.tt import ccl
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS

    def gather_sp(t, out=None):
        return ccl.all_gather(t, 2, SP_AXIS, out=out)

    def gather_tp(t, out=None):
        return ccl.all_gather(t, 2, TP_AXIS, out=out)

    batch = p_views.rebuild_batch_on()
    trace = batch and p_views.rebuild_trace_on()
    kv_cls, key_cls = p_views.KVCache, p_views.BlockKeyCache
    if direct and trace:
        from .cache import PagedKeys, PagedValues

        kv_cls, key_cls = PagedValues, PagedKeys

    def warm(view):
        view.warm()
        view.warm_rebuild()
        if batch:
            view.warm_rebuild_all()

    def keys(chunk):
        view = key_cls(store, chunk, max_seq)
        view.set_gathers(gather_tp, gather_sp)
        warm(view)
        return view

    kv = kv_cls(store)
    kv.set_broadcast(gather_sp)
    warm(kv)
    store.attach_kv_cache(kv)
    main = keys(p.chunk)
    if trace:
        kv.set_broadcast_out(gather_sp)
        kv.warm_rebuild_trace(capture=False)
        main.set_gathers_out(gather_tp, gather_sp)
        main.warm_rebuild_trace(capture=False)
        kv._late_capture = main._late_capture = True
    for chunk in sizes:
        if chunk != p.chunk:
            store.attach_key_block(keys(chunk))
    store.attach_key_block(main)  # The default size must be attached last.
    if trace and len(sizes) > 1:
        store.warm_rebuild_traces(gather_tp, gather_sp, capture=False)
        for view in store.key_blocks.values():
            view._late_capture = True

    if os.environ.get("PONE_STORE_SWITCH_HALO") == "1":
        halos = p_views.SwitchHalos(store, layers=list(p.runtime.layer_ids), users=users)
        mapper = ttnn.ReplicateTensorToMesh(store.md)
        zeros = [
            ttnn.from_torch(
                torch.zeros(1, 1, width, 512),
                device=store.md,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=mapper,
            )
            for width in (128, 192)
        ]
        try:
            halos.warm(*zeros)
        finally:
            for tensor in zeros:
                ttnn.deallocate(tensor)
        store.attach_switch_halos(halos)
        if getattr(store, "carry_all", None) is not None:
            halos.warm_batch(store.carry_all)


def _build(m, cap, lane, layers, vision_install, log):
    # Import the release P modules after compose_env has selected their settings.
    from models.demos.deepseek_v41_flash_d_p.tt import ccl, store_api
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS

    if profile().adaptive_prefill:
        from ..ops.moe.prefill_mesh.mesh_scatter import topology

        topology(m.md, workspace=m.workspace)
    slots = int(os.environ.get("DSV41_PONE_P_SLOTS", "1"))
    max_seq = pone_driver.p_max_seq()
    resume = os.environ.get("PONE_WIRE_RESUME") == "1"
    with _compile_sources(resume):
        from .readout import PrefillTail
        from .runtime import Ac4kPInProc

        p = Ac4kPInProc(m.md, nslot=slots, max_seq=max_seq, log=log, n_layers=layers, vision_install=vision_install)
        if os.environ.get("PONE_P_TRACE_RUN") == "1":
            p.runtime.enable_ptraces()
        if getattr(p.runtime, "vision", None) is not None:
            p.runtime.vision.warm()
        sizes = tuple(sorted(p.runtime.sizes())) if lane else (p.chunk,)
        if sizes != tuple(cap.sizes):
            raise ValueError(f"P runtime serves {sizes}, driver expects {cap.sizes}")
        tail = PrefillTail(m, p.chunk, sizes=p.runtime.sizes())
        store = p_store.PagedPStore(m, chunk_sizes=sizes)
        if store_api.carry_batch_on():
            store.attach_carry_batch(list(p.runtime.layer_ids))
        store.warm()
        if resume:
            _attach_views(
                store,
                p,
                sizes,
                max_seq,
                int(m.B),
                direct=profile().adaptive_prefill
                and m.workspace.verify
                and tuple(p.runtime.layer_ids) == tuple(range(40)),
            )

    if resume and store_api.p_slabs_off():
        pone_wire.release_p_slabs_all(p, sizes, slots, log=log)
    if os.environ.get("PONE_WIRE_RING_LOADER") == "1":
        loader = p_views.RingCarryLoader(store, lambda t, out: ccl.all_gather(t, 2, SP_AXIS, out=out))
        state = p.runtime.state(p.kv, 0)
        ring = state.window[p.runtime.layer_ids[0]].ring.t
        loader.warm(ring)
        store.attach_ring_loader(loader)
        if store_api.load_batch_on():
            store.attach_load_batch(int(os.environ.get("PONE_WIRE_LOAD_NL", len(p.runtime.layer_ids))))
            store.warm_load_batch(ring)
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set

    extend = (
        profile().adaptive_prefill
        and p.chunk == 5120
        and p_trace_set.trace_b_on()
        and p_trace_set.start_class_on(p.chunk)
    )
    backend_cls = _AdaptiveBackend if extend else pone_wire.PoneBackend
    inner = backend_cls(m, p, store, tail, slots=slots, log=log)
    if os.environ.get("PONE_WIRE_WARM", "1") == "1":
        inner.warm(int(os.environ.get("PONE_WIRE_WARM_USER", int(m.B) - 1)))
    backend = pone_wire.wrap_apc(m, inner, cap.sizes, log)
    if hasattr(m, "mem_report"):
        m.mem_report("AC4K P + store + tail built and warmed")
    return backend


def build_backend(m, vision_install=None, log=print):
    """Build the SP4 backend, releasing any owned process-wide providers on failure."""
    pone_wire.compose_env(log=log)
    layers = int(os.environ.get("P7_P_LAYERS", "40"))
    pone_wire.check_env(layers=None if layers == 40 else layers)
    from models.demos.deepseek_v41_flash_d_p.tt import engram, vision_p, weight_share, weight_source

    cap = pone_driver.PCapacity.from_env()
    lane = pone_driver.lane_on()
    if len(cap.sizes) != (2 if lane else 1) or cap.sizes[-1] != cap.step_tokens:
        raise ValueError(f"Invalid P sizes {cap.sizes} for step {cap.step_tokens} and lane={lane}")
    pone_wire.apc_of(m)
    pone_wire.check_mesh_l1_small(m.md, lane, log=log)
    if weight_source.provider() is not None or engram.shared_installed() or vision_p.ACTIVE is not None:
        raise RuntimeError("AC4K P requires exclusive use of the P weight providers")
    if id(m.md) in weight_share._REC:
        raise RuntimeError("The mesh already owns recorded P weights")
    provider = Ac4kWeightProvider(m)
    shared = pone_wire.engram_share_on()
    weight_source.install(provider)
    try:
        if shared:
            pone_wire.install_shared_engram(m, log=log)
        result = _build(m, cap, lane, layers, vision_install, log)
        m.weights.finish_prefill()
        return result
    except Exception:
        if weight_source.provider() is provider:
            if vision_p.ACTIVE is not None and vision_p.ACTIVE.mesh is m.md:
                vision_p.ACTIVE._pool.shutdown(wait=True)
                vision_p.ACTIVE = None
            weight_share.clear(m.md)
            if shared:
                engram.install_shared(None)
            weight_source.install(None)
        raise
