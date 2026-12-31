# SPDX-License-Identifier: Apache-2.0
"""DP32 graph bindings. The model owns all device parameters."""

import torch

import ttnn

from ...upstream.flash_d_p.tt import mm_configs
from ...upstream.flash_d_p.tt.common import DRAM, compute_config, gemm_input
from ...upstream.flash_d_p.tt.residual import build_residual
from .ffn import ExpertLayer
from .tensors import distinct


class Engram:
    def __init__(self, mesh, layer, hasher, columns, table, staging, weight, add):
        self.mesh, self.layer, self.hasher = mesh, layer, hasher
        self.columns, self.table, self.staging = columns, table, staging
        self.weight, self.add = weight, add
        self.ckc = compute_config(mesh)

    def gather(self, tokens, prefix, target=None):
        if self.staging is not None:
            return self.staging.gather(tokens, prefix, target)

        def ids(row, history):
            tail = self.hasher.new_tail()
            if history is not None:
                _, tail = self.hasher.hashes(history[-self.hasher.tail_len :], self.layer, tail)
            return self.hasher.hashes(row, self.layer, tail)[0]

        indices = torch.stack([ids(row, prefix[j] if prefix is not None else None) for j, row in enumerate(tokens)])
        vals = self.table.rows(indices.flatten()).reshape(*tokens.shape, -1)
        return distinct(self.mesh, vals.bfloat16(), ttnn.bfloat16, True, target=target)

    def __call__(self, x, mix, rows):
        if self.columns is not None:
            rows = self.columns.fetch(rows)
        mapped = mm_configs.linear(
            gemm_input(rows),
            self.weight,
            site="engram_kv",
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc,
            memory_config=DRAM,
        )
        out, _, _ = self.add.add(x, mapped, mix)
        return out


class Block:
    def __init__(self, cfg, i, layer, down_return, *, hot_expert_assist):
        self.layer = i
        self.engram = layer.engram
        self.attn_mix = layer.attn_mix
        self.ffn_mix = layer.ffn_mix
        self.attn_norm = layer.attn_norm
        self.ffn_norm = layer.ffn_norm
        self.attention = layer.attention
        self.attn_res = build_residual(cfg)
        self.ffn_res = build_residual(cfg, step="ffn_residual")
        self.experts = ExpertLayer(layer.experts, down_return, hot_expert_assist=hot_expert_assist)

    def __call__(self, h, pre, batch, controls, engram=None):
        if self.engram is not None:
            h = self.engram(h, pre, engram)
        amix, collapsed = self.attn_mix.fused(h, pre)
        a = self.attention(self.attn_norm(collapsed), batch)
        mid = self.attn_res(h, amix, a)
        fmix, fused = self.ffn_mix.fused(mid, amix)
        x = self.ffn_norm(fused)
        live = batch.query
        f = self.experts(x if live is None else live.select(x), *controls)
        if live is not None:
            f = live.restore(x, f)
        out, _ = self.ffn_res.fused(mid, fmix, f)
        return out, fmix
