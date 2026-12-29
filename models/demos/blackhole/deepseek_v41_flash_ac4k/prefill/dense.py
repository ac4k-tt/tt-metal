# SPDX-License-Identifier: Apache-2.0
"""Bind both Prefill sizes to the resident projections and exchange TP8 activations."""

from copy import copy

import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import indexer, mm_configs, weight_share, weight_source
from models.demos.deepseek_v41_flash_d_p.tt.attention import TtWindowAttention, attention_weights
from models.demos.deepseek_v41_flash_d_p.tt.ccl import dealloc
from models.demos.deepseek_v41_flash_d_p.tt.common import (
    DRAM,
    act_dtype,
    attn_compute_config,
    bf16_activations,
    compute_config,
    gemm_dtype,
)
from models.demos.deepseek_v41_flash_d_p.tt.compressor import TtCompressor
from models.demos.deepseek_v41_flash_d_p.tt.cores import from_torch, sub_cores
from models.demos.deepseek_v41_flash_d_p.tt.engram_add import TtEngramAdd
from models.demos.deepseek_v41_flash_d_p.tt.engram_kv import TtEngramKv
from models.demos.deepseek_v41_flash_d_p.tt.mhc import TtHcMixes
from models.demos.deepseek_v41_flash_d_p.tt.norm import TtDistributedRmsNorm
from models.demos.deepseek_v41_flash_d_p.tt.q_a import TtAttnInProj
from models.demos.deepseek_v41_flash_d_p.tt.rope import indexer_glue
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings
from models.demos.deepseek_v41_flash_d_p.tt.sparse_attention import TtSparseAttention


def _exchange(x, join, split, *, out=None):
    return ttnn.experimental.all_to_all_async_generic(
        x,
        in_dim=join,
        out_dim=split,
        persistent_output_buffer=out,
        num_links=2,
        memory_config=DRAM,
        cluster_axis=1,
    )


class _GatherProjections:
    """Keep all K products on one chip. Only exchange whole activation and weight tiles."""

    def _own_weights(self, mesh, w, wdim):
        if not (self.stock and self.sp32 and self.glue and bf16_activations()):
            raise ValueError("TP8 Prefill projections require stock SP32 attention with BF16 residual rows")
        if not self.ckc.fp32_dest_acc_en or self.ckc.math_approx_mode:
            raise ValueError("TP8 Prefill projections require FP32 accumulation and exact math")
        native, self.buffers = w["tp_projections"]
        self.wq_b, self.wo_a, self.wo_b = native.wq_b, native.wo_a, native.wo_b
        self.hidden = int(self.wo_b.shape[-1])

    def _linear(self, x, weight, site, dtype):
        return mm_configs.linear(x, weight, site=site, dtype=dtype, compute_kernel_config=self.ckc, memory_config=DRAM)

    def _q_proj(self, q_resid):
        # One TP8 rank has 4096 consecutive query columns. Project the
        # rows of all eight ranks and return the 32768 columns of our rows.
        x = q_resid
        if not (self.q_prescaled and x.dtype == gemm_dtype()):
            x = ttnn.multiply(x, self.scale, dtype=gemm_dtype(), memory_config=DRAM, sub_core_grids=sub_cores(x))
        long_lane = x.dtype == ttnn.bfloat8_b and tuple(x.shape) == (1, 1, 160, 1280)
        if long_lane:
            rows = self.buffers.gather(x, 2, self.buffers.query_rows)
        else:
            rows = ttnn.all_gather(x, dim=2, cluster_axis=1, memory_config=DRAM)
        if x is not q_resid:
            dealloc(x)
        q = self._linear(rows, self.wq_b, "attn.wq_b", ttnn.bfloat16)
        if not long_lane:
            dealloc(rows)
        ordered = _exchange(q, 3, 2)
        dealloc(q)
        return ordered

    def _out_wo(self, oa, rows):
        # The decode shard has one leading zero head. Match the original
        # SP32 projection by consuming only its remaining 4096 rows.
        grouped = _exchange(oa, 2, 1)
        dealloc(oa)
        ttnn.slice(self.wo_a, [0, 0, self.d, 0], list(self.wo_a.shape), output_tensor=self.buffers.unpadded)
        a = self._linear(grouped, self.buffers.unpadded, "attn.wo_a", gemm_dtype())
        dealloc(grouped)
        if (
            self.ckc.math_fidelity == ttnn.MathFidelity.HiFi2
            and a.dtype == ttnn.bfloat8_b
            and act_dtype() == ttnn.bfloat16
        ):
            z = self.buffers.project(a, self.wo_b)
            dealloc(a)
            return z
        # Assemble the complete 8192 inputs. Convert Wb from K shards to
        # 640-column shards using one reusable model-wide destination.
        joined = ttnn.all_gather(a, dim=3, cluster_axis=1, memory_config=DRAM)
        dealloc(a)
        _exchange(self.wo_b, 2, 3, out=self.buffers.output_b)
        b = self._linear(joined, self.buffers.output_b, "attn.wo_b", act_dtype())
        dealloc(joined)
        ordered = _exchange(b, 3, 2)
        dealloc(b)
        return ordered


class _GatherWindow(_GatherProjections, TtWindowAttention):
    pass


class _GatherSparse(_GatherProjections, TtSparseAttention):
    pass


class _BoundProjections:
    """Run the release attention constructor with the main size's three prepared matrices."""

    def _own_weights(self, mesh, w, wdim):
        src = w["source"]
        if src.mesh is not mesh or (self.stock, self.glue, self.sp32) != (src.stock, src.glue, src.sp32):
            raise ValueError("Prefill sizes must use the same attention projection layout")
        self.wq_b, self.wo_a, self.wo_b, self.hidden = src.wq_b, src.wo_a, src.wo_b, src.hidden


class _WindowView(_BoundProjections, TtWindowAttention):
    pass


class _SparseView(_BoundProjections, TtSparseAttention):
    pass


class SizeInputs:
    """Short-lived host inputs required by the release's size-dependent constructors.

    The release weight registry prevents device uploads, but its builders still
    request the original host inputs before looking up a weight. Keep those
    inputs only until both sizes exist. The large attention, Engram and expert
    projections are bound directly on device and never enter this cache.
    """

    def __init__(self, checkpoint):
        self._ck = checkpoint
        self.weight_map = checkpoint.weight_map
        self._host = {}
        self._sinks = {}

    def weight(self, name, dtype):
        mode = weight_share.mode()
        if mode == "reuse":
            return self._host[name, dtype]
        tensor = self._ck.weight(name, dtype)
        if mode == "record":
            self._host[name, dtype] = tensor
        return tensor

    def attention(self, model, layer, rope, views=None):
        if views is not None and "tp_projections" in views.sources:
            w = {"tp_projections": views.sources["tp_projections"], "attn_sink": views.sources["sink"]}
            window, sparse = _GatherWindow, _GatherSparse
        elif model.size_of is None:
            w = attention_weights(self._ck, layer) if views is None else views.attention_weights()
            self._sinks[layer] = w["attn_sink"]
            window, sparse = TtWindowAttention, TtSparseAttention
        else:
            src = model.size_of.blocks[layer].attention
            w = {"source": src, "rel7": src.ext, "attn_sink": self._sinks[layer]}
            window, sparse = _WindowView, _SparseView
        args = model.mesh, model.cfg, w, rope, model.tables
        if model.cfg.ratio(layer):
            return sparse(*args, model.sparse_tables())
        return window(*args)


def _bind(mesh, label, tensor, dtype, shape, *, host_shape=None, extra=None):
    if (
        tensor.device() is not mesh
        or tuple(tensor.shape) != (1, 1, *shape)
        or tensor.dtype != dtype
        or tensor.layout != ttnn.TILE_LAYOUT
        or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        raise ValueError(f"Incompatible resident P weight at {label}: {tensor.shape} {tensor.dtype}")
    return weight_share.site(mesh, label, host_shape or shape, extra, lambda: tensor)


def final_norm(model, head):
    """Build distinct RMSNorm workspaces over the head's replicated FP32 row."""
    mesh, cfg = model.mesh, model.cfg
    w = head.norm_weight if head is not None else None
    if w is None:
        w = model._size_inputs.weight("norm.weight", torch.float32)
    if head is None:  # A partial model without a serving head.
        return TtDistributedRmsNorm(mesh, w, cfg.eps, split=False, dtype=act_dtype())
    if model.size_of is None:
        with weight_share.recording(mesh):
            _bind(
                mesh,
                "TtDistributedRmsNorm.weight",
                head.norm_w,
                ttnn.float32,
                (1, cfg.dim),
                host_shape=(cfg.dim,),
                extra=(None, None),
            )
    with weight_share.reusing(mesh):
        return TtDistributedRmsNorm(mesh, w, cfg.eps, split=False, dtype=act_dtype())


class _InputProjection(TtAttnInProj):
    def __init__(self, mesh, weight):
        self.mesh, self.full_rows = mesh, True
        self.cols = {"wq_a": (0, 1280), "wkv": (1280, 1792)}
        self.width = 1792
        self.attn_ckc = attn_compute_config(mesh)
        self.weight = _bind(
            mesh,
            "TtAttnInProj.weight",
            weight,
            ttnn.bfloat8_b,
            (5120, self.width),
            extra=((None, None), tuple(self.cols)),
        )


class _EngramProjection(TtEngramKv):
    def __init__(self, mesh, weight):
        self.mesh, self.own_rows = mesh, True
        self.hidden, self.k, self.width = 5120, 6144, 3200
        self.ckc = compute_config(mesh)
        self.weight = _bind(
            mesh,
            "TtEngramKv.weight",
            weight,
            ttnn.bfloat8_b,
            (self.k, self.width),
            host_shape=(1, 1, self.k, 8 * self.width),
            extra=(None, 3),
        )


class _Compressor(TtCompressor):
    def __init__(self, model, ratio, weights, index, key):
        self.mesh, self.ratio, self.tables = model.mesh, ratio, model.tables
        self.rope = model.compress_rope(ratio)
        if not self.rope.stock or ratio not in (1, 2):
            raise ValueError("Shared compressor keys require the release RoPE layout")
        cfg = model.cfg
        self.full_rows = self.stock = self.bf16 = True
        self.hd, self.idx = cfg.head_dim, cfg.index_dim
        self.ckc = attn_compute_config(self.mesh)
        # Only wk has the same format on both paths. P consumes the unquantized
        # BF16 compression projection and FP32 norm coefficients.
        matrix = weights["wkv"] if ratio == 1 else torch.cat((weights["wkv"], weights["wgate"]))
        w = matrix.T.contiguous()
        if not torch.equal(w.bfloat16().float(), w):
            raise ValueError("Expected BF16-exact compressor projection")
        self.proj_w = weight_share.site(
            self.mesh,
            "TtCompressor.proj_w",
            w.shape,
            None,
            lambda: from_torch(
                w.reshape(1, 1, cfg.dim, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            ),
        )
        self.norm = TtDistributedRmsNorm(self.mesh, weights["norm"], cfg.eps, split=False, dtype=ttnn.bfloat16)
        self.wk = _bind(self.mesh, "TtCompressor.wk", key, ttnn.bfloat16, (self.hd, self.idx))
        self.k_norm = TtDistributedRmsNorm(self.mesh, index["k_norm"], cfg.eps, split=False, dtype=ttnn.bfloat16)
        self.glue_partial = indexer_glue() and settings.get("HC_TP_SUM") == "gather_add"
        self.pool_site = self.layer = None


class DenseViews:
    """One layer's inputs. Only its modules retain references when construction finishes."""

    def __init__(self, model, layer, owner, sources):
        if not (
            model.own
            and bf16_activations()
            and settings.get("DENSE_WEIGHTS") == "bfp8"
            and settings.get("FFN_NORM_DTYPE") == "bf16"
            and weight_share.mode() == ("reuse" if getattr(model, "size_of", None) is not None else "record")
        ):
            raise ValueError("Resident P projections require the multi-size BF16 / BFP8 serving profile")
        self.model, self.layer, self.owner, self.sources = model, layer, owner, sources

    def hc(self, kind):
        cfg = self.model.cfg
        # Decode loads (fn, base, scale). The release Prefill constructor
        # consumes precisely those FP32 inputs in (fn, scale, base) order.
        fn, base, scale = self.sources["mhc"][kind]
        return TtHcMixes(
            self.model.mesh, fn, scale, base, cfg.dim, cfg.eps, cfg.hc_eps, cfg.sinkhorn_iters, rows=self.model.own
        )

    def attention_weights(self):
        ext = weight_source.dense(self.layer)
        if ext is not None:
            return {"rel7": ext, "attn_sink": self.sources["sink"]}
        return dict(self.sources["projections"], attn_sink=self.sources["sink"])

    def norm(self, weight):
        # Start from the release's whole-row RMSNorm configuration, before
        # output sites are reserved. Each call owns its statistics cache.
        result = copy(self.model.final_norm_mod)
        if result.split or result.gather or result.hidden != 5120 or result.out_dtype != ttnn.bfloat16:
            raise ValueError("Expected a whole-row BF16 RMSNorm")
        result._stats_widths = {}
        result.site = None
        result.weight = _bind(
            self.model.mesh,
            "TtDistributedRmsNorm.weight",
            weight,
            ttnn.float32,
            (1, result.hidden),
            host_shape=(result.hidden,),
            extra=(None, None),
        )
        return result

    def input_projection(self):
        return _InputProjection(self.model.mesh, self.owner.attention.wqkv)

    def engram_projection(self):
        return _EngramProjection(self.model.mesh, self.sources["engram"])

    def engram_add(self):
        model = self.model
        q, k = self.sources["engram_gate"]
        return TtEngramAdd(model.mesh, q, k, model.cfg.dim, model.cfg.eps, rows=model.rows, own_rows=model.own)

    def compressor(self, ratio):
        return _Compressor(
            self.model, ratio, self.sources["compressor"], self.sources["indexer"], self.owner.attention.indexer.wk
        )

    def indexer(self, rope):
        mesh, cfg, i = self.model.mesh, self.model.cfg, self.layer
        if not rope.stock:
            raise ValueError("Shared indexer queries require interleaved RoPE pairs")
        cls = indexer.TtIndexer
        if cfg.is_cand_source(i):
            cls = indexer.TtCandidateIndexer
        elif cfg.uses_candidates(i):
            cls = indexer.TtReindexer
        args = mesh, self.sources["indexer"], cfg, cfg.ratio(i), rope, self.model.chunk
        if weight_share.mode() == "reuse":
            return cls(*args, full_rows=True)
        src = self.owner.attention.indexer
        _bind(mesh, "TtIndexer.wq_b", src.wq_b, ttnn.bfloat8_b, (1280, cfg.index_heads * cfg.index_dim))
        _bind(
            mesh,
            "TtIndexer.wproj",
            src.wproj,
            ttnn.bfloat16,
            (cfg.dim, cfg.index_heads),
            host_shape=(cfg.index_heads, cfg.dim),
        )
        # Preserve the release indexer's private geometry and scratch allocation.
        # Both projection sites resolve to the two tensors registered above.
        with weight_share.reusing(mesh):
            return cls(*args, full_rows=True)
