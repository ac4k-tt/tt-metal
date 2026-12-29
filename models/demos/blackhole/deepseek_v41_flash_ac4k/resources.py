# SPDX-License-Identifier: Apache-2.0
"""Model-owned weight bindings, paged history and startup workspace choices."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Workspace:
    """The Verify allocation is per service. Both P sizes use the same decision."""

    slots: int
    verify: bool
    projection_buffers: object | None = None

    @property
    def verify_rows(self):
        return 6 * self.slots if self.verify else 0

    @property
    def gather_prefill_weights(self):
        # Both service capacities consume the resident TP8 shards.
        return self.projection_buffers is not None

    def row_cache(self, chunk):
        if chunk == 1024:
            return 6
        if chunk == 5120:
            # Verify's shared Down projection needs five activation rows in L1.
            # Each additional cached row would consume 34,816 bytes per core.
            return 5 if self.verify else 10
        raise ValueError(f"Unexpected Prefill chunk: {chunk}")


@dataclass(frozen=True)
class BlockWorkspace:
    """Layer-local storage that can be rebound on the ordered model command queue.

    Logits, taps, angle tables, history and control rows have longer lifetimes
    and stay with their respective graphs.
    """

    front: object
    qkv: object
    attention_output: object
    ffn: object


@dataclass(frozen=True)
class ModelState:
    """References to the authoritative live objects. No tensor storage or per-graph copies."""

    pool: object
    sink: object
    indexers: dict
    key_owners: dict
    attention: dict
    tap_lengths: dict

    @classmethod
    def bind(cls, model):
        return cls(model.pool, model.sink, model.dec_idx, model.index_owner, model.attns, model.tap_n)


class ModelWeights:
    """Keep the model's actual tensors, including format-specific projections, in one place."""

    def __init__(self, *, projection_buffers=None):
        self.projection_buffers = projection_buffers
        self.layers = {}
        self.embedding = self.head = None
        self.engram = {}
        self.engram_tables = None
        self._pending = {}
        self._checkpoint = None

    def register(self, i, layer, source=None):
        self.layers[i] = layer
        if source is not None:
            from models.demos.deepseek_v41_flash_d_p.tt import weight_source

            attn = source["attn"]
            self._pending[i] = {
                "indexer": source.get("indexer"),
                "compressor": source["compressor"],
                "mhc": source["mhc"],
                "q_norm": attn["q_norm"],
                "kv_norm": attn["kv_norm"],
                "sink": attn["attn_sink"],
            }
            if weight_source.dense_source(i) == "own":
                if self.projection_buffers is not None:
                    self._pending[i]["tp_projections"] = layer.attention, self.projection_buffers
                else:
                    # Keep the loader's exact BF16 matrices until the
                    # replicated SP32 layout has been constructed.
                    self._pending[i]["projections"] = {key: attn[key] for key in ("wq_b", "wo_a", "wo_b")}

    def bind_boundaries(self, embedding, head, engram):
        self.embedding = embedding
        self.head = head
        self.engram = engram
        for i, layer in engram.items():
            if self._pending:
                self._pending[i]["engram_gate"] = layer.prefill_gate
            layer.prefill_gate = None

    def prefill_checkpoint(self, path):
        from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint

        if self._checkpoint is None:
            self._checkpoint = Checkpoint(path)
        return self._checkpoint

    def prefill_embedding(self, mesh, path):
        if self.embedding is None:
            from .prefill.embedding import load_shard

            self.embedding = load_shard(mesh, self.prefill_checkpoint(path))
        return self.embedding

    def prefill_sources(self):
        return self._pending

    def finish_prefill(self):
        # Do not discard these on a failed compile: the same model can retry.
        self._pending.clear()
        if self.head is not None:
            self.head.norm_weight = None

    def dense_views(self, model, layer):
        if not self._pending:
            return None
        from .prefill.dense import DenseViews

        src = self._pending[layer]
        if model.cfg.is_engram(layer):
            src = dict(src, engram=self.engram[layer].wkv_T)
        return DenseViews(model, layer, self.layers[layer], src)

    def experts(self, layer):
        resident = self.layers[layer]
        experts = resident.moe.decode.expert_state
        splitk = getattr(experts, "splitk_weights", None)
        return {
            "layout": "ep4_etp8",
            "layer": layer,
            "mesh": resident.mesh_device,
            "ring": splitk(layer) if splitk is not None else (experts.tt_w0_w1, experts.tt_w2),
            "gate": resident.moe.gate,
            "shared": resident.shared,
            "mesh_config": resident.mesh_config,
            "ccl": resident.ccl,
        }

    @staticmethod
    def _extend_draft_sinks(draft, sinks):
        """Reuse the empty rows of each existing sink tile for two more queries."""
        import torch

        import ttnn

        mapper = ttnn.ShardTensor2dMesh(draft.md, dims=(None, 0), mesh_shape=(draft.rows, draft.cols))
        for a, sink in zip(draft.attn, sinks, strict=True):
            table = torch.zeros(draft.cols, 32, 32)
            local = (sink.float() / a.scale).reshape(draft.cols, 8)
            table[:, 1:25, 0] = local.repeat(1, 3)
            host = ttnn.from_torch(
                table.reshape(-1, 32), dtype=a.sinks.dtype, layout=a.sinks.layout, mesh_mapper=mapper
            )
            ttnn.copy_host_to_device_tensor(host, a.sinks)

    def load_draft(self, model, n, max_pos):
        """Only the model reads the three MTP stages. All K views share their device weights."""
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_weights import _Shards
        from models.demos.blackhole.deepseek_v41_flash.tt.mtp import BLOCK, ChunkedDrafter

        from .draft.mtp import DSparkDrafter
        from .draft.weights import load_mtp_stage

        chunk = model.U if BLOCK * model.U <= 32 else 4
        if model.U % chunk:
            raise ValueError(f"Cannot split {model.U} users into draft groups of {chunk}")
        sh = _Shards()
        stages = [load_mtp_stage(i, sh) for i in range(3)]
        win = model.step_groups.get(0)
        base = DSparkDrafter(
            model.md,
            model.mc,
            model.ccl,
            stages,
            self.embedding,
            self.head,
            draft_head=sh.get("head.weight") if os.environ.get("DSV41_DRAFT_HEAD_BF16") == "1" else None,
            users_per_row=chunk,
            n=n,
            max_pos=max_pos,
            share_rope=win if win is not None and win.max_pos == max_pos else None,
        )
        # The shared projection reads BFP8_B. An explicitly requested BF16
        # vocabulary must reach the drafter's ordinary HiFi4 matmul instead.
        if model.verify is not None and base.head_w_d is None and os.environ.get("DSV41_DRAFT_SAMPLE_RM", "1") == "1":
            from .ops.lm_head.program import DraftProjection

            # The five-position stream has one tile row for either startup capacity.
            # All width views keep the same projection and the model's head tensor.
            base.projection = DraftProjection(model.md, base.T_d, self.head.head_w)
            # Only the small sink vectors and mHC scale/bias constants are
            # used at graph binding. Drop the host projection and expert tensors.
            self.draft_sinks = tuple(s["attn"]["attn_sink"] for s in stages)
            self.draft_mixes = tuple((s["mhc"]["attn"][1:], s["mhc"]["ffn"][1:]) for s in stages)
        return base if model.U == chunk else ChunkedDrafter(base, model.U // chunk)
