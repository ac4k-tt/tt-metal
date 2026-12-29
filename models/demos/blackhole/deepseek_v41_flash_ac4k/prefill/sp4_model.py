# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""SP4 × TP8 P-only construction with AC4K's resident EP4 × ETP8 experts.

Adapted from v0.28.2 models/demos/deepseek_v41_flash_d_p/tt/model.py.
TtDS41Model._init and TtDS41Block.__init__ select concrete classes at load
time. Keep the constructors here, in the original weight recording order.
The release runs the forward pass and shares the main block's weights
with the smaller geometry.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config, block_steps
from models.demos.deepseek_v41_flash_d_p.reference.weights import EngramTable
from models.demos.deepseek_v41_flash_d_p.tt import (
    ccl,
    chunk_scalars,
    history_gather,
    host_alloc,
    lean,
    weight_share,
    weight_source,
)
from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowTables
from models.demos.deepseek_v41_flash_d_p.tt.collapse import TtHcCollapse
from models.demos.deepseek_v41_flash_d_p.tt.common import (
    DRAM,
    attn_sp32,
    bf16_activations,
    own_rows,
    set_load_layer,
)
from models.demos.deepseek_v41_flash_d_p.tt.compressor import TtCompressor, compressor_weights
from models.demos.deepseek_v41_flash_d_p.tt.cores import init_caps
from models.demos.deepseek_v41_flash_d_p.tt.engram import TtEngramRows, engram_hasher
from models.demos.deepseek_v41_flash_d_p.tt.engram_add import build_engram_add
from models.demos.deepseek_v41_flash_d_p.tt.engram_kv import build_engram_kv
from models.demos.deepseek_v41_flash_d_p.tt.indexer import build_indexer, share_kbuf, share_kbuf_on, topk_local
from models.demos.deepseek_v41_flash_d_p.tt.kv import TtWindowKv, attn_in_weights
from models.demos.deepseek_v41_flash_d_p.tt.layout import HC
from models.demos.deepseek_v41_flash_d_p.tt.mhc import NG, build_hc
from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Block, TtDS41Model
from models.demos.deepseek_v41_flash_d_p.tt.norm import build_norm
from models.demos.deepseek_v41_flash_d_p.tt.q_a import TtAttnInProj, TtQa
from models.demos.deepseek_v41_flash_d_p.tt.residual import build_residual
from models.demos.deepseek_v41_flash_d_p.tt.rope import indexer_glue
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

from .dense import SizeInputs, final_norm
from .embedding import bind_table, lookup_columns
from .moe import Ac4kPrefillMoE


class _SharedEngramTable(EngramTable):
    """Expose the serving model's raw FP8 rows and E8M0 scales to the release host path."""

    def __init__(self, source, rows, dim):
        self.weight = source.w.view(torch.uint8)
        self.scale = source.s.view(torch.uint8)
        self.num_rows, self.dim = rows, dim
        if self.weight.shape != (rows, dim) or self.scale.shape != (rows, dim // 32):
            raise ValueError("The shared Engram table does not match the model config")


class Ac4kPrefillBlock(TtDS41Block):
    """Build the release block's modules in order, with one EP4 MoE at the experts step."""

    def __init__(self, model, layer: int):
        cfg, mesh, ck, i = model.cfg, model.mesh, model._size_inputs, layer
        main = model.size_of.blocks[i] if model.size_of is not None else None
        self.model, self.cfg, self.mesh, self.layer = model, cfg, mesh, i
        set_load_layer(i)
        self.steps = block_steps(cfg, i)
        r = cfg.ratio(i)
        self.kv_src, self.idx_src = cfg.kv_source_of(i), cfg.index_source_of(i)
        rope = model.rope(r)
        self.own = model.own
        source = weight_source.provider()
        views = source.dense_views(model, i) if hasattr(source, "dense_views") else None
        if views is None:
            self.attn_hc = build_hc(mesh, ck, cfg, i, "attn_hc", rows=self.own)
            self.ffn_hc = build_hc(mesh, ck, cfg, i, "ffn_hc", rows=self.own)
        else:
            self.attn_hc = views.hc("attn")
            self.ffn_hc = views.hc("ffn")
        self.collapse = TtHcCollapse(n=cfg.hc)
        self.fused, self.post_collapse = model.fused, model.post_collapse
        self.fold, self.sp32 = ccl.glue_fold(), attn_sp32()

        # Keep the BF16 q_resid when the indexer and attention both consume it.
        readers = {step.name for step in self.steps if "q_resid" in step.inputs}
        self.norm_gemm = (
            settings.get("NORM_GEMM_DTYPE") == "on"
            and self.sp32
            and settings.get("GEMM_INPUTS") == "bfp8"
            and settings.get("NORM_IMPL") == "on"
        )
        qr_bfp8 = self.norm_gemm and readers <= {"attention"}
        qr_twin = self.norm_gemm and readers == {"attention", "indexer"}
        if views is None:
            self.attn_norm = build_norm(mesh, ck, cfg, i, "attn_norm", rows=self.sp32)
            self.ffn_norm = build_norm(mesh, ck, cfg, i, "ffn_norm", gather=False, rows=True)
        else:
            self.attn_norm = views.norm(views.owner.attn_norm_w)
            self.ffn_norm = views.norm(views.owner.ffn_norm_w)
        self.attn_res = build_residual(cfg)
        self.ffn_res = build_residual(cfg, step="ffn_residual")
        for hc, norm in ((self.attn_hc, self.attn_norm), (self.ffn_hc, self.ffn_norm)):
            hc.norm = norm if model.norm_in_mhc and not norm.split and norm.out_dtype == ttnn.bfloat16 else None

        if views is None:
            proj = (
                TtAttnInProj(mesh, attn_in_weights(model.ck, cfg, i), full_rows=self.sp32)
                if main is None
                else main.q_a.proj
            )
            q_norm = ck.weight(f"layers.{i}.attn.q_norm.weight", torch.float32)
            kv_norm = ck.weight(f"layers.{i}.attn.kv_norm.weight", torch.float32)
        else:
            proj = views.input_projection()
            q_norm, kv_norm = views.sources["q_norm"], views.sources["kv_norm"]
        q_scale = float(cfg.head_dim) ** -0.5
        self.q_a = TtQa(
            mesh,
            proj,
            q_norm,
            cfg.eps,
            gamma_scale=q_scale if qr_bfp8 else 1.0,
            dtype=ttnn.bfloat8_b if qr_bfp8 else None,
        )
        self.q_a.twin = qr_twin and self.q_a.norm.out_dtype == ttnn.bfloat16
        self.kv = TtWindowKv(mesh, proj, kv_norm, cfg.eps, rope, cfg.rope_dim)
        self.compressor = None
        if cfg.is_kv_source(i):
            if views is None:
                self.compressor = TtCompressor(
                    mesh, compressor_weights(ck, i), cfg, r, model.compress_rope(r), model.tables, full_rows=self.sp32
                )
            else:
                self.compressor = views.compressor(r)
            self.compressor.layer = i
        self.indexer = None
        if cfg.is_index_source(i):
            if views is None:
                self.indexer = build_indexer(
                    mesh, ck, cfg, i, model.max_seq, model.chunk, rope=rope, full_rows=self.sp32
                )
            else:
                self.indexer = views.indexer(rope)
            self.indexer.local = topk_local()
            if main is not None and share_kbuf_on():
                share_kbuf(self.indexer, main.indexer)
        self.attention = ck.attention(model, i, rope, views)
        assert self.attention.sp32 or self.attention.ext is not None, "OWN_ROWS needs ATTN_SP32_PROJ=on"
        self.attention.keep_rows = True
        if qr_bfp8:
            assert self.attention.stock, "Prescaled q_resid requires stock attention"
            assert self.attention.scale == q_scale, (self.attention.scale, q_scale)
            self.attention.q_prescaled = True

        self.engram_kv = self.engram_add = None
        if cfg.is_engram(i):
            if main is not None:
                self.engram_kv = main.engram_kv
            elif views is not None:
                self.engram_kv = views.engram_projection()
            else:
                self.engram_kv = build_engram_kv(mesh, model.ck, cfg, i, own_rows=self.own)
            if views is not None and views.sources["engram_gate"] is not None:
                self.engram_add = views.engram_add()
            else:
                self.engram_add = build_engram_add(mesh, ck, cfg, i, rows=model.rows, own_rows=self.own)

        if main is None:
            shared = weight_source.experts(i)
            if shared is None or shared.get("layout") != "ep4_etp8":
                raise ValueError(f"SP4 prefill requires resident EP4 × ETP8 weights for layer {i}")
            self.moe_block = Ac4kPrefillMoE(mesh, cfg, i, model.chunk, self.own, shared)
        else:
            self.moe_block = main.moe_block.at_chunk(model.chunk)
        self.router = self.experts = self.shared = None
        self.ffn_hc.feed = None
        self.norm_into_moe = self._moe_xq_ready = False
        self.router_wts = indexer_glue()
        self.fns = self._fns()
        last = {name: s.name for s in self.steps for name in s.inputs}
        self.dead = {
            s.name: [n for n in dict.fromkeys(s.inputs) if last[n] == s.name and n != "in"] for s in self.steps
        }
        self._protect = frozenset()


class Ac4kPrefillModel(TtDS41Model):
    """Use the release's weight recording context and exact decoder skip policy."""

    def build_size(self, chunk):
        """Keep the shared embedding lookup on every SP4 and DP4 lane."""
        chunk = int(chunk)
        if chunk == self.chunk:
            return self
        if self.size_of is not None or self.tail_of is not None:
            raise ValueError("Only the main Prefill model can build other sizes")
        if chunk not in self.sizes:
            self.sizes[chunk] = Ac4kPrefillModel(
                self.mesh,
                self.path,
                self.layers,
                self.max_seq,
                chunk,
                weight_cache=self.weight_cache,
                size_of=self,
            )
            self._size_inputs = None
        return self.sizes[chunk]

    def _init(self, mesh, model_path, layers, max_seq, chunk, lm_head, hasher, weight_cache, tail_of, size_of):
        if tail_of is not None:
            return super()._init(
                mesh, model_path, layers, max_seq, chunk, lm_head, hasher, weight_cache, tail_of, size_of
            )

        t0 = time.time()
        settings.thaw()
        if settings.get("HOST_GLUE") == "on":
            settings.snapshot()
        self.own = own_rows()
        if not self.own or settings.get("MOE_IMPL") != "block" or settings.get("FFN_FEED") != "off":
            raise ValueError("EP4 prefill requires OWN_ROWS=on, MOE_IMPL=block and FFN_FEED=off")
        self.skip_mode = self.loaded_skip = settings.get("DECODER_SKIP")
        if self.skip_mode != "exact" or settings.get("DEEP_LAYERS") == "tail":
            raise ValueError("P-only serving requires DECODER_SKIP=exact and DEEP_LAYERS=all")
        self.mesh, self.path = mesh, str(model_path)
        self.sp, self.tp = tuple(mesh.shape)
        self.max_seq, self.chunk = int(max_seq), int(chunk)
        if (self.sp, self.tp) != (4, 8) or self.chunk not in (1024, 5120):
            raise ValueError(f"Invalid SP4 × TP8 prefill geometry {tuple(mesh.shape)}, chunk {self.chunk}")
        self.rows = self.chunk // (self.sp * self.tp)
        init_caps(mesh)
        self.weight_cache = weight_cache
        self.cfg = cfg = Config.from_dir(self.path) if size_of is None else size_of.cfg
        self.ck = weight_source.provider().m.weights.prefill_checkpoint(self.path) if size_of is None else size_of.ck
        self._size_inputs = SizeInputs(self.ck) if size_of is None else size_of._size_inputs
        self.layers = sorted(layers)
        self.tail_of, self.size_of = None, size_of
        self.sizes = {}
        self.fused = settings.get("MHC_FUSED") == "on"
        if bf16_activations():
            off = [k for k in ("MHC_FUSED", "GLUE_FOLD", "ROPE_IMPL", "NORM_IMPL") if settings.get(k) != "on"]
            assert not off, f"BF16_ACTIVATIONS=on needs {off} on"
        self.post_collapse = (
            settings.get("POST_COLLAPSE") == "on"
            and self.fused
            and bf16_activations()
            and settings.get("HC_SINKHORN") == "sfpu_fp32"
            and ccl.glue_fold()
        )
        self.norm_in_mhc = self.post_collapse and settings.get("NORM_IN_MHC") == "on"
        ccl.configure()
        lean.configure()
        for i in self.layers:
            missing = [j for j in cfg.sources(i) if j not in self.layers]
            assert not missing, f"layer {i} reads missing source layers {missing}"
        ccl.setup(mesh)
        self.ffn_feed = None
        self.tables = WindowTables(mesh, self.chunk)
        self._rope, self._crope, self._sparse = {}, {}, None
        self.state = None
        self._load_engram(hasher)
        self._hide = (
            settings.get("HISTORY_GATHER_HIDE") == "on"
            and settings.get("STATIC_TABLES") == "off"
            and history_gather.mode() == "rows"
        )
        self._pf_start = self._kpf_start = None
        self._load_boundaries(lm_head)

        self.blocks = {}
        for i in self.layers:
            self.blocks[i] = Ac4kPrefillBlock(self, i)
        if weight_share.mode() != "record":
            self._size_inputs = None
        self._init_chunk_state()
        host_alloc.reserve_sites(self)
        host_alloc.reserve_forks(self)
        # No user of the Engram buffers runs before the model is built. Keep
        # them owner-local until even the last block has loaded successfully.
        for tensor in (*self._engram_full.values(), *self._engram_share.values()):
            ccl.pin(mesh, tensor)
        if self.engram_dev is not None:
            for tensor in (*self.engram_dev.out.values(), self.engram_dev.emb_ids):
                ccl.pin(mesh, tensor)
        self.load_seconds = time.time() - t0

    def _load_engram(self, hasher):
        mesh, cfg = self.mesh, self.cfg
        ids = [i for i in self.layers if cfg.is_engram(i)]
        if self.size_of is not None:
            if self.size_of.engram_dev is not None:
                raise ValueError("Multiple Prefill sizes require host Engram tables")
            self.engram = {i: self.size_of.engram[i] for i in ids}
        else:
            if ids:
                hasher = hasher or engram_hasher(self.path, cfg)
            if ids and settings.get("ENGRAM_TABLE") == "shared":
                tables = weight_source.provider().m.host_rows.tables
                counts = dict(zip(cfg.raw["engram_layer_ids"], cfg.raw["engram_num_embeddings"]))
                sources = {i: _SharedEngramTable(tables[i], counts[i], cfg.engram_dim) for i in ids}
            else:
                sources = {i: EngramTable(self.ck, i) for i in ids}
            self.engram = {i: TtEngramRows(mesh, hasher, sources[i], i) for i in ids}
        self._engram_dev, self._engram_jobs = {}, {}
        self._engram_pool = None
        if self.engram and settings.get("ENGRAM_ASYNC") == "on":
            self._engram_pool = ThreadPoolExecutor(1, thread_name_prefix="engram-async")
        self.engram_times, self.engram_acc = {}, {}
        self._host_hide = self._engram_pool is not None and bool(settings.get("HOST_HIDE"))
        self._hide_threads = int(settings.get("HOST_HIDE_THREADS"))
        self._hide_defer = int(settings.get("HOST_HIDE_DEFER"))
        self._engram_pending, self._hide_trigger = {}, None
        self._engram_full, self._engram_share = {}, {}

        def reserve_full(i, rows):
            buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.chunk // self.sp, rows.width]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, DRAM
            )
            self._engram_full[i] = buf

        if self._host_hide:
            if settings.get("ENGRAM_HOST_IMPL") == "numba":
                sys.setswitchinterval(float(settings.get("HOST_HIDE_SWITCH_MS")) / 1e3)
            if all(r.format == "bfp8" for r in self.engram.values()):
                for i, rows in self.engram.items():
                    reserve_full(i, rows)
        if chunk_scalars.on():
            for i in self._engram_full:
                self._engram_share[i] = self.engram[i].allocate_tp(self.chunk)

        self.engram_dev = self._emb_ids = self.engram_dev_load_s = None
        if self.size_of is not None:
            return
        if self.engram and (settings.get("ENGRAM_DEVICE") == "on" or settings.get("ENGRAM_DEVICE_TABLES") == "on"):
            from models.demos.deepseek_v41_flash_d_p.tt.engram_device import EngramLookup, fits, load_table

            if fits(mesh, cfg):
                start = time.time()
                nums = dict(zip(cfg.raw["engram_layer_ids"], cfg.raw["engram_num_embeddings"]))
                tables = {i: load_table(mesh, self.ck, i, nums[i], self.weight_cache) for i in ids}
                self.engram_dev = EngramLookup(mesh, hasher, tables, self.chunk)
                for i, rows in self.engram.items():
                    if i not in self._engram_full:
                        reserve_full(i, rows)
                self.engram_dev_load_s = time.time() - start

    def _load_boundaries(self, lm_head):
        mesh, cfg = self.mesh, self.cfg
        weights = weight_source.provider().m.weights
        if self.size_of is None:
            embedding = weights.prefill_embedding(mesh, self.path)
            self.embed_w = bind_table(mesh, cfg, embedding)
        else:
            self.embed_w = self.size_of.embed_w
        self.vocab = cfg.vocab_size
        self.pre_w = NG if self.fused else HC
        pre0 = torch.zeros(self.chunk, self.pre_w)
        pre0[..., 0] = 1.0
        self.pre0 = self._rows_to_device(pre0)
        assert self.pre0.shape[-2] == self.rows, (self.pre0.shape, self.rows)
        self.final_collapse = TtHcCollapse(n=cfg.hc)
        self.final_norm_mod = final_norm(self, weights.head)
        self.head_w = self.ck.weight("head.weight", torch.float32) if lm_head else None

    def embed(self, tokens, start=0, dev_ids=None):
        if self.embed_w.shape[-1] != self.cfg.dim:
            return super().embed(tokens, start, dev_ids)
        if dev_ids is None:
            dev_ids = self._emb_ids if self._emb_ids is not None else self._host_emb_ids(tokens)
        shard = lookup_columns(dev_ids, self.embed_w)
        if getattr(self, "vis", None) is not None:
            shard = self.vis.override(shard)
        return self._embed_rest(shard)

    def _init_chunk_state(self):
        cfg = self.cfg
        self.deep, self.deep_src, self.tail_rows, self._deep_set = [], None, 0, frozenset()
        self._skip, self._snap, self._last = False, True, False
        self._req, self._write_from = 0, None
        self._build_decoder()
        self.replay, self.replay_rows, self.last_rows = False, 0, 0
        if self.decoder:
            rows = len(self.decoder) * (cfg.window - 1) + cfg.window
            self.last_rows = -(-rows // 32) * 32
        self.tail, self.tail_chunk, self._tail_mode, self._tail_at = None, 0, False, None
        self.tail_load_seconds = 0.0

        # Liveness of shared sparse attention buffers, as in TtDS41Model._init.
        self.memo_last = None
        if indexer_glue():
            last = {}
            for i in self.layers:
                if cfg.ratio(i):
                    last[("comp", cfg.kv_source_of(i))] = i
                    last[("index", cfg.index_source_of(i))] = i
                if cfg.is_index_source(i):
                    last[("keys", cfg.kv_source_of(i))] = i
            self.memo_last = {}
            for slot, i in last.items():
                self.memo_last.setdefault(i, []).append(slot)
