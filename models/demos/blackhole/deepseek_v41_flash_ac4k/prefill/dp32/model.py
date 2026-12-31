# SPDX-License-Identifier: Apache-2.0
"""Owner of standalone DP32 resources. Graph bindings can be retired without reloading the model."""

from pathlib import Path

import ttnn

from ...ops.moe.ep32.routing import rank_ids
from ...ops.moe.ep32_down_return import DownReturnConfig, Ep32Workspace
from ...upstream.flash.tt.ckpt_stamp import ensure_stamp
from ...upstream.flash.tt.device_head import DSV41DeviceHead
from ...upstream.flash_d_p.reference.ds41_ref import Config
from ...upstream.flash_d_p.tt import ccl
from ...upstream.flash_d_p.tt.common import DRAM
from ...upstream.flash_d_p.tt.cores import init_caps
from ...upstream.flash_d_p.tt.engram import engram_hasher
from ...upstream.flash_d_p.tt.indirect import Ind
from ...upstream.flash_d_p.tt.page_copy import PageCopy
from .cache import Batch, History
from .graph import Dp32Graph
from .loader import Dp32Weights
from .tensors import Angles, replica
from .weights import MESH


class LocalHead(DSV41DeviceHead):
    """Use the existing collapse and norm boundaries with a full per-rank vocabulary."""

    def __init__(self, mesh, cfg, norm_w, head_w):
        self.md, self.eps, self.cols = mesh, cfg.eps, 1
        self.dtype = ttnn.bfloat8_b
        self.norm_w = norm_w
        self.head_w = head_w

        def config(fidelity):
            return ttnn.init_device_compute_kernel_config(
                mesh.arch(), math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False, packer_l1_acc=False
            )

        self.ckc = config(ttnn.MathFidelity.HiFi2)
        self.ckc32 = config(ttnn.MathFidelity.HiFi4)

    def logits(self, x, tag="head"):
        return ttnn.matmul(
            x, self.head_w, dtype=ttnn.float32, compute_kernel_config=self.ckc, core_grid=ttnn.CoreGrid(x=8, y=8)
        )

    def last(self, streams, pre, rows):
        def select(x):
            source = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            out = ttnn.empty(
                [1, 1, 1, x.shape[-1]], dtype=x.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM, device=self.md
            )
            PageCopy(self.md, source, out, table=rows)(source, out, Ind(0), 0, 1)
            return ttnn.to_layout(out, ttnn.TILE_LAYOUT, memory_config=DRAM)

        selected = ttnn.typecast(select(streams), ttnn.float32)
        mixes = ttnn.slice(select(pre), [0, 0, 0, 0], [1, 1, 1, 4])
        return self.forward(ttnn.reshape(selected, [1, 1, 4, 5120]), mixes)


def load_head(mesh, ck, cfg):
    norm = replica(mesh, ck.weight("norm.weight").reshape(1, 1, 1, -1), ttnn.float32)
    head = replica(mesh, ck.get("head.weight").t()[None, None], ttnn.bfloat8_b)
    return LocalHead(mesh, cfg, norm, head)


class Dp32Workspace:
    def __init__(self, mesh):
        self.programs = Ep32Workspace.acquire(mesh)
        self.ranks = None
        self.angles = {}

    def prepare(self, mesh, cfg, capacity):
        self.ranks = rank_ids(mesh)
        self.angles = {k: Angles(mesh, cfg, i, capacity, stride=k or 1) for k, i in ((0, 0), (1, 20), (2, 2))}

    def close(self, mesh):
        self.programs.release(mesh)
        self.ranks = None
        self.angles.clear()


class Dp32Prefill:
    """Standalone text model on a dedicated mesh, mirroring PrefillOnlyModel ownership.

    extend commits a common-length prefix block for all ranks. complete is
    read-only with respect to that prefix and accepts independent suffix
    lengths. No suffix is implicitly published to another request.
    """

    def __init__(
        self,
        mesh,
        checkpoint,
        cache,
        *,
        capacity=131072,
        num_layers=40,
        log=print,
        engram_cache=None,
        down_return=None,
        expert_layout=None,
        hot_expert_assist=False,
    ):
        if tuple(mesh.shape) != MESH or not 1 <= num_layers <= 40 or capacity % 128 or capacity < 128:
            raise ValueError("DP32 needs the physical Galaxy and a whole number of 128-token cache windows")
        if down_return is not None and not isinstance(down_return, DownReturnConfig):
            raise TypeError("Expected a DownReturnConfig or None")
        if not isinstance(hot_expert_assist, bool):
            raise TypeError("hot_expert_assist must be a bool")
        if hot_expert_assist and (down_return is not None or expert_layout is not None):
            raise ValueError("hot_expert_assist requires the native layout and separate return")
        self.hot_expert_assist = hot_expert_assist
        self.mesh, self.capacity = mesh, capacity
        self.down_return = down_return
        self.prefill = self.state = None
        self.weights = Dp32Weights(expert_layout)
        self.workspace = Dp32Workspace(mesh)
        try:
            self._load(checkpoint, cache, num_layers, log, engram_cache)
            self.compile_prefill()
        except BaseException:
            self.close()
            raise

    def _load(self, checkpoint, cache, num_layers, log, engram_cache):
        mesh = self.mesh
        if not Path(cache, "ckpt_id.json").is_file():
            raise ValueError("Expected the model's stamped EP32 weight cache")
        ensure_stamp(cache, str(checkpoint))
        if engram_cache is not None:
            if not Path(engram_cache, "ckpt_id.json").is_file():
                raise ValueError("Expected a stamped Engram column table")
            ensure_stamp(engram_cache, str(checkpoint))
        init_caps(mesh)
        ccl.configure()
        self.cfg = cfg = Config.from_dir(str(checkpoint))
        if (
            cfg.n_layers,
            cfg.dim,
            cfg.n_experts,
            cfg.topk_experts,
            cfg.inter,
            cfg.window,
            cfg.head_dim,
            cfg.index_topk,
            cfg.cand_block,
            cfg.cand_topk_blocks,
        ) != (40, 5120, 384, 6, 2304, 128, 512, 512, 8, 2048):
            raise ValueError("The checkpoint does not match DeepSeek V4.1 Flash")
        ck = self.weights.prefill_checkpoint(str(checkpoint))
        self.state = History(mesh, self.capacity, cfg)
        self.workspace.prepare(mesh, cfg, self.capacity)
        self.weights.embedding = replica(mesh, ck.get("embed.weight"), ttnn.bfloat16, False)
        self.weights.head = load_head(mesh, ck, cfg)
        hasher = engram_hasher(str(checkpoint), cfg) if num_layers > 1 else None
        for i in range(num_layers):
            if cfg.is_kv_source(i):
                self.state.reserve(i)
            self.weights.load_layer(mesh, ck, cfg, i, self.workspace, cache, hasher, engram_cache)
            log(f"DP32 layer {i} loaded")

    def compile_prefill(self):
        if self.workspace is None:
            raise RuntimeError("Cannot bind a closed DP32 model")
        if self.prefill is not None:
            raise RuntimeError("DP32 Prefill is already bound")
        self.prefill = Dp32Graph(self)
        return self.prefill

    @property
    def graph(self):
        if self.prefill is None:
            raise RuntimeError("DP32 Prefill is closed or unbound")
        return self.prefill

    @property
    def history(self):
        return self.state

    @property
    def tail(self):
        return self.state.tail

    @tail.setter
    def tail(self, tokens):
        self.state.tail = tokens

    @property
    def head(self):
        return self.weights.head

    @property
    def layers(self):
        return self.graph.layers

    @property
    def angles(self):
        return self.workspace.angles

    @property
    def ranks(self):
        return self.workspace.ranks

    @property
    def final_source(self):
        return self.graph.final_source

    @final_source.setter
    def final_source(self, layer):
        self.graph.final_source = layer

    @property
    def _trace(self):
        return self.prefill._trace if self.prefill is not None else None

    def prepare(self, tokens, lengths=None, *, target=None):
        return self.graph.prepare(tokens, lengths, target=target)

    def forward(self, inputs, batch, final):
        return self.graph.forward(inputs, batch, final)

    def extend(self, tokens):
        graph = self.graph
        graph.release_trace()
        batch = Batch(self.state, self.state.tip, tokens.shape[1])
        inputs = graph.prepare(tokens)
        graph.forward(inputs, batch, False)
        tail = tokens[:, -(self.cfg.engram_ngram - 1) :].clone()
        batch.commit()
        self.state.tail = tail

    def complete(self, tokens, lengths=None):
        return self.graph.complete(tokens, lengths)

    def capture(self, tokens, lengths=None):
        return self.graph.capture(tokens, lengths)

    def release_trace(self):
        if self.prefill is not None:
            self.prefill.release_trace()

    def reset(self):
        self.graph.release_trace()
        self.state.reset()

    def close_graphs(self):
        if self.prefill is not None:
            ttnn.synchronize_device(self.mesh)
            self.prefill.close()
            self.prefill = None

    def close(self):
        if self.workspace is None:
            return
        if self.prefill is None:
            ttnn.synchronize_device(self.mesh)
        self.close_graphs()
        self.workspace.close(self.mesh)
        self.workspace = self.state = self.weights = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
