# SPDX-License-Identifier: Apache-2.0
"""One Prefill graph family for a serving model or a dedicated Prefill-only owner."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import torch

import ttnn

from models.demos.blackhole.deepseek_v41_flash.tt import (
    apc_paged_model,
    common,
    p_store,
    p_tail,
    pone_driver,
    pone_wire,
    prefill_paged,
)
from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import PagedKVPool
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_handoff import PagedStateSink
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_taps import PrefillTaps, taps_possible

from .. import galaxy_topology, loader
from ..config import VERIFY_BATCHES
from ..model import Ac4kModel
from ..resources import ModelState, ModelWeights, Workspace
from . import backend as prefill_backend
from . import vision as prefill_vision
from .weights import Ac4kPrefillWeights


class Ac4kPrefill:
    """Bind P to a model. The legacy mesh/batch constructor owns a P-only instance."""

    def __init__(self, mesh_device, batch_size=None, *, apc=True, log=print, retry=None):
        self.driver = None
        self._capture = None
        self._owns_model = batch_size is not None
        if self._owns_model:
            PrefillOnlyModel(mesh_device, batch_size, apc=apc, log=log, retry=retry, graph=self)
        else:
            self._bind(mesh_device)

    def _bind(self, model):
        from models.demos.deepseek_v41_flash_d_p.tt import ccl

        self.model, self.md = model, model.md
        self._vision = None
        self._runtime = None
        self._plans = {}
        self._programs = {}
        self._tables = {}
        self._workspaces = []
        prior = ccl._PINS.get(id(self.md))
        self._borrowed_pins = {id(t) for t in prior[1]} if prior and prior[0] is self.md else set()
        self._shares_engram = pone_wire.engram_share_on()

    @contextmanager
    def startup(self):
        """Account for P allocations made before the release returns its driver."""
        from models.demos.deepseek_v41_flash_d_p.tt import vision_p

        try:
            with self._track_collectives():
                yield
        except Exception:
            self._vision = vision_p.ACTIVE if getattr(vision_p.ACTIVE, "mesh", None) is self.md else None
            self._stop_uploads()
            self._uninstall_sources()
            if self._runtime is not None or self._plans or self._programs or self._tables or self._workspaces:
                ttnn.synchronize_device(self.md)
                self._release_collectives()
                if self._runtime is not None:
                    self._release_lane_pins(self._runtime)
            self._runtime = None
            raise

    def build_backend(self, vision):
        def install(rt):
            # P can fail after pinning its inputs, before returning a backend.
            self._runtime = rt
            return vision(rt) if vision is not None else None

        result = prefill_backend.build_backend(self.model, vision_install=install, log=self.model.log)
        self._runtime = pone_wire.inner_of(result).p.runtime
        self._vision = getattr(self._runtime, "vision", None)
        return result

    @property
    def weights(self):
        return self.model.weights

    @property
    def state(self):
        return self.model.state

    def compile(self, driver):
        """Finish building both DP4 origins after SP4 has registered its two sizes."""
        from .schedule import install

        if self.driver is not None:
            raise RuntimeError("Prefill is already compiled for this model")
        if self.model.workspace.verify:
            from ..ops.moe.moe_verify_binding import check_experts

            backend = pone_wire.inner_of(driver.backend)
            for size in backend.sizes:
                with backend.p.as_size(size):
                    blocks = backend.p.model.blocks
                    for i, layer in self.weights.layers.items():
                        check_experts(i, blocks[i].moe_block.routed, layer.moe._verify_layer)
        self.driver = install(self.model, driver)
        return self.driver

    def capture(self, user=None, *, store=False, chunks=True):
        if self.driver is None:
            raise RuntimeError("Ac4kPrefill is closed or uncompiled")
        if self._capture is not None:
            return self._capture
        with self._track_collectives():
            return self._capture_traces(user, store, chunks)

    def _capture_traces(self, user, store, chunks):
        backend = pone_wire.inner_of(self.driver.backend)
        if store and hasattr(backend, "capture_store_traces"):
            backend.capture_store_traces()
        if not chunks:
            return None
        if getattr(self.driver, "graph", None) is not None:
            self.driver.graph.capture()
        self._capture = backend.capture_traces(self.model.B - 1 if user is None else user)
        return self._capture

    def capture_traces(self):
        return self.model.capture_traces() if self._owns_model else self.capture()

    def run(self, items, **kwargs):
        if self.driver is None:
            raise RuntimeError("Ac4kPrefill is closed or uncompiled")
        return self.driver.run(items, **kwargs)

    @staticmethod
    def release_dp(driver):
        # P's SP traces can outlive the worker's DP callbacks.
        graph = getattr(driver, "graph", None)
        if graph is not None:
            ttnn.synchronize_device(graph.md)
            graph.close()
            driver.graph = None

    @contextmanager
    def _track_collectives(self):
        # The release retains prepared reduce-scatter programs in a process-wide LRU.
        # P also binds new input/output addresses during eager runs between
        # warm-up and capture. Keep ownership of those prepared variants.
        from ttnn.bringup.combine_rf.sparse_all_gather_2d import _PLAN_CACHE as sparse_plans
        from ttnn.bringup.fabric_reduce_scatter_ttnn.fabric_reduce_scatter import (
            _DESC_CACHE,
            _FAST_PREP,
            _PLAN_CACHE,
            _SCRATCH_CACHE,
            _SEM_CACHE,
        )

        from .unified_moe import shared_tables

        tables = shared_tables(self.md)
        # The hashed path holds its own copy of the plan and semaphore references.
        caches = (_FAST_PREP, _SCRATCH_CACHE, _SEM_CACHE, _PLAN_CACHE, sparse_plans)
        workspaces = [(cache, set(cache)) for cache in caches]
        plans = ("_ac4k_tp8_gather_routes", "_ac4k_gather_plans", "_two_row_fabric_ports", "_ac4k_prefill_mesh_routes")
        new_plans = [name for name in plans if not hasattr(self.md, name)]
        existing = {key: id(record) for key, record in _DESC_CACHE.items()}
        groups = self._prepared_groups()
        for key, record in _DESC_CACHE.items():
            if record[0] is self.md and key not in self._programs:
                self._programs[key] = id(record) if self._prepared_group(key) in groups else None
        try:
            yield
        finally:
            for cache, before in workspaces:
                for key, entry in cache.items():
                    if key not in before and entry[0] is self.md:
                        self._workspaces.append((cache, key, entry))
            for key, table in shared_tables(self.md).items():
                if key not in tables:
                    self._tables[key] = table
            for name in new_plans:
                if hasattr(self.md, name):
                    self._plans[name] = getattr(self.md, name)
            # Record identities without pinning LRU entries that could be evicted.
            for key, record in _DESC_CACHE.items():
                if existing.get(key) != id(record) and record[0] is self.md:
                    self._programs[key] = id(record)

    @staticmethod
    def _prepared_group(key):
        # v0.28.2 keys end with (hashed, prepared, input, scratch, output).
        # Eager requests can rebind the input/output of a P program after warmup.
        if isinstance(key, tuple) and key[-5:-3] == ("hashed", "prepared"):
            return key[:-3], key[-2]
        return None

    def _prepared_groups(self):
        groups = {self._prepared_group(k) for k, owner in self._programs.items() if owner is not None}
        groups.discard(None)
        return groups

    def _release_collectives(self):
        from ttnn.bringup.fabric_reduce_scatter_ttnn.fabric_reduce_scatter import _DESC_CACHE

        from .unified_moe import release_shared

        release_shared(self.md, owned=self._tables)
        self._tables.clear()
        groups = self._prepared_groups()
        for key, record in list(_DESC_CACHE.items()):
            if record[0] is not self.md:
                continue
            if key in self._programs:
                owned = self._programs[key] == id(record)
            else:
                owned = self._prepared_group(key) in groups
            if owned:
                del _DESC_CACHE[key]
        self._programs.clear()
        # Other descriptors on the same mesh may still refer to the scratch
        # addresses or semaphores, including a descriptor the caller replaced.
        if any(record[0] is self.md for record in _DESC_CACHE.values()):
            # The registration flag and its process-wide link plans must agree.
            self._plans.pop("_two_row_fabric_ports", None)
        else:
            for cache, key, entry in self._workspaces:
                if cache.get(key) is entry:
                    del cache[key]
        self._workspaces.clear()
        for name, plan in self._plans.items():
            if getattr(self.md, name, None) is plan:
                delattr(self.md, name)
        self._plans.clear()

    def _stop_uploads(self):
        if self._vision is not None:
            # An upload job may still be enqueueing on the second device queue.
            self._vision._pool.shutdown(wait=True)

    def _uninstall_sources(self):
        from models.demos.deepseek_v41_flash_d_p.tt import engram, vision_p, weight_share, weight_source

        # The process-wide router hook would otherwise keep the entire P runtime alive.
        if self._vision is not None and vision_p.ACTIVE is self._vision:
            vision_p.ACTIVE = None
        self._vision = None
        if getattr(weight_source.provider(), "m", None) is self.model:
            weight_share.clear(self.md)
            if self._shares_engram:
                engram.install_shared(None)
            weight_source.install(None)

    def _release_lane_pins(self, runtime):
        """Return the two lanes' private load-time buffers after retiring their traces."""
        from models.demos.deepseek_v41_flash_d_p.tt import ccl

        entry = ccl._PINS.get(id(self.md))
        if entry is None or entry[0] is not self.md:
            return
        # The release pins the embedding IDs and the local and gathered Engram
        # rows of each chunk model. Other pins include reusable mesh-wide sites.
        lanes = [(runtime.model, runtime._ptrace_ids)]
        lanes.extend((lane["model"], lane["_ptrace_ids"]) for lane in runtime._lanes.values())
        private = set()
        for model, ids in lanes:
            private.add(id(ids))
            private.update(map(id, model._engram_full.values()))
            private.update(map(id, model._engram_share.values()))
            # IdsReorder keeps its own gather output alive, registering only
            # its Python identity in _KEEP. Retire that identity before reuse.
            reorder = getattr(model, "_ids_reorder", None)
            if reorder is not None and reorder._gat is not None:
                private.add(id(reorder._gat))
        private.difference_update(self._borrowed_pins)
        ccl._KEEP.difference_update(private)
        # history_gather already deallocated its retired buffers and removed
        # them from _KEEP. Its Python wrappers are still held by this list.
        pins = entry[1]
        pins[:] = [t for t in pins if id(t) in ccl._KEEP or id(t) in self._borrowed_pins]

    def _retire(self):
        if self.driver is None:
            return
        for user in tuple(self.driver.lc.lives):
            self.driver.abort(user)
        self._stop_uploads()
        ttnn.synchronize_device(self.md)
        inner = pone_wire.inner_of(self.driver.backend)
        if inner.p.runtime.ptraces is not None:
            inner.p.runtime.ptraces.release_all()
        if getattr(self.driver, "graph", None) is not None:
            self.driver.graph.close()
            self.driver.graph = None
        store = inner.store
        views = [store.kv_cache, store.key_block, *store.key_blocks.values()]
        for view in {id(v): v for v in views if v is not None}.values():
            view.free_trace()
        self._uninstall_sources()
        # Every replay needs the sender credits at the captured addresses.
        # Drop only this instance's plans, after the last trace is retired.
        self._release_collectives()
        self._release_lane_pins(inner.p.runtime)
        self.driver = self._capture = self._runtime = None

    def close(self):
        if self._owns_model:
            self.model.close()
        else:
            self._retire()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PrefillOnlyModel:
    """Build the release P driver, its paged state and both sizes without a resident Decode model.

    Use the sp4-prefill or adaptive-prefill specification and open the mesh before construction.
    One instance owns the process-wide P runtime. Use driver.run with pone_driver.PItem
    pieces and driver.abort(user) to release a request. If a partial request holds
    the last P slot, the release driver calls retry(request_id) for the blocked
    request or raises PBusy when no callback is supplied. Use the context manager or
    call close() before shutting down the dedicated mesh. The caller owns the mesh.
    """

    # The release uses the same paged state for a P-only request and a colocated
    # request. Keep its page release and prefix invalidation rules in one place.
    release_user = Ac4kModel.release_user
    drop_key_exports = Ac4kModel.drop_key_exports
    flush_key_exports = Ac4kModel.flush_key_exports

    def __init__(self, mesh_device, batch_size, *, apc=True, log=print, retry=None, graph=None):
        from models.demos.deepseek_v41_flash_d_p.tt import engram, vision_p, weight_source

        if batch_size not in VERIFY_BATCHES or not galaxy_topology.ac4k_prefill_enabled():
            raise ValueError("Ac4kPrefill requires the SP4 x TP8 P-only profile with B4, B8 or B16")
        nl = int(os.environ.get("P7_P_LAYERS", "40"))
        if not 1 <= nl <= 40 or (nl == 1 and pone_wire.engram_share_on()):
            raise ValueError(f"Invalid number of P layers for this Engram profile: {nl}")
        if apc and (not apc_paged_model.enabled() or os.environ.get("DSV41_PONE_APC") != "1"):
            raise ValueError("Paged P requires DSV41_APC_PAGED=1 and DSV41_PONE_APC=1")
        if weight_source.provider() is not None or engram.shared_installed() or vision_p.ACTIVE is not None:
            raise RuntimeError("Ac4kPrefill requires exclusive use of the P weight providers")
        pone_wire.compose_env(log=log)
        pone_wire.check_env(layers=nl)
        self.md, self.log = mesh_device, log
        self.weights = ModelWeights()
        self.workspace = Workspace(batch_size // 4, verify=False)
        self.prefill = graph if graph is not None else Ac4kPrefill(self)
        if graph is not None:
            graph._bind(self)
        self.draft = self.verify = None
        # Mesh validation itself registers the TP line and sparse link plans.
        with self.prefill.startup():
            galaxy_topology.validate_two_row_mesh(mesh_device)
            self.rows, self.cols = tuple(mesh_device.shape)
            self.B, self.U = batch_size, batch_size // self.rows
            self.Up = int(os.environ.get("DSV41_PREFILL_UP", str(self.U)))
            if not 1 <= self.Up <= self.U:
                raise ValueError(f"DSV41_PREFILL_UP must be in [1, {self.U}]")
            self.layer_ids = list(range(nl))
            self.max_ctx = pone_driver.p_max_seq()
            # Match the release pool dtype and window length, including drafter taps.
            self.kv_dtype = common._env_setup(ttnn.bfloat16, self.B, self.max_ctx, self.rows)
            self._init_store(apc)
            self._load_weights()
            self.state = ModelState.bind(self)
            if apc:
                if Ac4kModel.enable_apc_paged(self) is None:
                    raise RuntimeError("Failed to initialize the P prefix cache")
            else:
                Ac4kModel._admit_idle(self)
                self.pool.sync_page_table()
            cap = pone_driver.PCapacity.from_env()
            vision = prefill_vision.vision_install_hook(cap, log=log)

            backend = self.prefill.build_backend(vision)
            driver = pone_driver.PPrefill(backend, cap, release_user=self.release_user, log=log, retry=retry)
            self.driver = self.prefill.compile(driver)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Retire consumers before releasing model storage. The caller owns the mesh."""
        if self.driver is None:
            return
        self.prefill._retire()
        self.driver = None
        self.state = self.weights = None
        # A context manager's target can outlive its block. In particular,
        # PoneApc holds the backend, so clearing the driver alone would keep
        # the runtime, both lanes and all their weights alive through self.
        self.apc_paged = self.sink = self.pool = None
        self.prefill_experts = self.head = self.attns = self.step_groups = None
        self.host_rows = self.hasher = self.dec_idx = self.index_owner = None
        self.tap_n = self.mc = self.ccl = None

    def capture_traces(self):
        """Capture the release P traces after all persistent allocations are in place."""
        if self.driver is None:
            raise RuntimeError("Ac4kPrefill is closed")
        return self.prefill.capture()

    def _init_store(self, apc):
        from models.demos.deepseek_v41_flash_d_p.tt.cores import init_caps
        from models.demos.gpt_oss.config import mesh_4x8

        from models.demos.blackhole.deepseek_v41_flash.tt.ccl_lean import make_lean, make_lean_sems
        from ..ops.collectives import two_row_collectives

        init_caps(self.md)
        self.mc = two_row_collectives(make_lean(mesh_4x8()), self.md)
        self.ccl = galaxy_topology.two_row_ccl_manager(self.md)
        make_lean_sems(self.ccl)
        self.num_pages = common.default_page_params(self.max_ctx, self.U)["page_max_num_blocks_per_dp"]
        if apc:
            self.num_pages += apc_paged_model.extra_pool_pages(self.U)
        scratch = 0
        if prefill_paged.MODE != "0":
            scratch = prefill_paged.scratch_rows(self.Up, int(os.environ.get("DSV41_PF_CMAX", "2048")))
        self.pool = PagedKVPool(
            self.md,
            self.U,
            self.num_pages,
            len(self.layer_ids),
            self.max_ctx + 128,
            ring_rows=int(os.environ.get("DSV41_RING_ROWS", "128")),
            dtype=self.kv_dtype,
            scratch_rows=scratch,
        )
        self.sink = PagedStateSink(self.md, self.pool, self.Up, decode_users=self.U)
        self.tap_n = {}
        if self.pool.ring_rows >= 255 and taps_possible(self.layer_ids):
            self.sink.taps = PrefillTaps(self.md, self.U)
        self.use_indexer = True
        self.index_owner, self.dec_idx = {}, {}
        for layer in p_store.SRC_RATIO:
            if layer in self.layer_ids:
                w = loader.load_layer(layer, max_seq_len=self.max_ctx + 64, with_moe=False, with_indexer=True)
                Ac4kModel._build_indexer(self, layer, w["meta"], w)

    def prefill_expert_weights(self, layer):
        if self.prefill_experts is None:
            raise RuntimeError("Ac4kPrefill is closed")
        return self.prefill_experts.experts(layer)

    def _load_weights(self):
        from models.demos.deepseek_v41_flash_d_p.tt import weight_source

        from models.demos.blackhole.deepseek_v41_flash.reference import ref_layer
        from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM, ROPE_DIM, rope_tables
        from models.demos.blackhole.deepseek_v41_flash.tt.engram import HostEngramRows, start_load_ram_background
        from models.demos.blackhole.deepseek_v41_flash.tt.engram_ragged import RaggedNgramHash
        from models.demos.blackhole.deepseek_v41_flash.tt.hostopt import TorchFastNgramHash
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_weights import _Shards
        from models.demos.blackhole.deepseek_v41_flash.tt.rope_compact import CompactRope

        from .readout import PrefillHead

        sh = _Shards()
        engram = tuple(i for i in (1, 14) if i in self.layer_ids)
        in_ram = os.environ.get("DSV41_ENGRAM_RAM", "1") == "1"
        background = None
        if in_ram and os.environ.get("DSV41_ENGRAM_RAM_BG") == "1":
            background = start_load_ram_background(sh, engram)
        self.prefill_experts = Ac4kPrefillWeights(self.md, self.mc, self.ccl, users_per_group=self.U)
        for layer in self.layer_ids:
            self.prefill_experts.experts(layer)

        # Rel7Weights supplies the release's compact plain and YaRN tables and
        # the upper layers' TP projections. P owns all remaining dense weights.
        self.step_groups = {}
        for layer in (0, 2):
            if layer in self.layer_ids:
                c, s = rope_tables(loader.rope_freqs(layer, self.max_ctx + 64))
                pad = (HEAD_DIM - ROPE_DIM, 0)
                rope = CompactRope(self.md, torch.nn.functional.pad(c, pad, value=1), torch.nn.functional.pad(s, pad))
                self.step_groups[layer] = SimpleNamespace(rope=rope)
        self.attns = {}
        for layer in self.layer_ids:
            a = self.attns[layer] = SimpleNamespace(ring_slot=layer)
            if weight_source.dense_source(layer) == "rel7":
                w = loader.load_layer(layer, max_seq_len=self.max_ctx + 64, with_moe=False)["attn"]
                a.wq_b, a.wo_a, a.wo_b = p_tail.upload_dense(
                    self.md, *p_tail.dense_host(w["wq_b"], w["wo_a"], w["wo_b"])
                )
            if layer in p_tail.PREV_CS_LAYERS:
                a.prev_cs = ttnn.zeros(
                    [1, 1, self.U, 1024], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md
                )

        if engram:
            self.host_rows = HostEngramRows(
                engram,
                max_batch_size=self.B,
                max_seq_len=self.max_ctx + 1024,
                tables=background[0] if background else None,
            )
            hasher = TorchFastNgramHash if os.environ.get("DSV41_PF_HASH_FAST") == "1" else RaggedNgramHash
            self.hasher = hasher(self.host_rows.engram.hash)
            if background:
                background[1].result()
            elif in_ram:
                self.host_rows.load_ram()
        self.head = PrefillHead(
            self.md, sh.get("norm.weight").float(), sh.get("head.weight"), ref_layer.model_args().norm_eps
        )
        self.weights.bind_boundaries(None, self.head, {})
        self.weights.prefill_experts = self.prefill_experts
