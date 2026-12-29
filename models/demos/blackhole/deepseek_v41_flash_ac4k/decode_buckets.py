# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import copy
import time

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import decode_buckets as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.decode_buckets import view_rows
from models.demos.blackhole.deepseek_v41_flash.tt.decoder import DSV41Decoder


class DecodeBucket(_tt.DecodeBucket):
    def __init__(self, model, Ub, log=print, ablate=()):
        m = model
        self.ablate = tuple(
            ablate
        )  # diagnostics (DSV41_BUCKET_ABLATE): 'prevcs' = own compressor-state buffer instead of the view, 'slab' = own [Ub] key slab instead of the shared prefix
        self.m, self.U_full, self.U, self.rows, self.cols = m, m.U, int(Ub), m.rows, m.cols
        self.B = self.rows * self.U
        self.log = log
        assert 1 <= self.U < self.U_full, (self.U, self.U_full)
        t0 = time.time()
        self.trace_id = None
        self.samp_trace = None
        self.last_logits = None
        self.rows_cat = None
        self._warm = False
        md = m.md
        attn_b, idx_b, built_b, moe_buffers = {}, {}, [], None
        warmed_moe = set()
        for L, layer, key in m.built:
            a = m.attns[L]
            ab = copy.copy(a)
            ab.T = self.U
            ab._ucfg = self._ucfg(a)
            if getattr(a, "prev_cs", None) is not None:
                if "prevcs" in self.ablate:
                    ab.prev_cs = ttnn.zeros(
                        [1, 1, self.U, 1024], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md
                    )
                else:
                    ab.prev_cs = view_rows(a.prev_cs, self.U)
            if getattr(a, "source", None) is not None:
                ab.source = attn_b[id(a.source)]
            if getattr(a, "indexer", None) is not None:
                if id(a.indexer) not in idx_b:
                    idx_b[id(a.indexer)] = self._clone_indexer(a.indexer, idx_b)
                ab.indexer = idx_b[id(a.indexer)]
            attn_b[id(a)] = ab
            lb = copy.copy(layer)
            lb.T = self.U
            lb.attention = ab
            lb.moe = layer.moe.for_batch(self.U, buffers=moe_buffers)
            if moe_buffers is None:
                moe_buffers = lb.moe.decode.buffers
            # Mixed buckets need one warmup per path, even when the first layers have no decode buffers.
            fused = lb.moe.decode.buffers is None
            if fused not in warmed_moe:
                lb.moe.warmup()  # steers the moe_compute global semaphore of this size to the top of L1 (see DSV41MoEBlock.warmup)
                warmed_moe.add(fused)
            built_b.append((L, lb, key))
        self.built = built_b
        self.step_groups = {}
        for k, ss in m.step_groups.items():
            sb = copy.copy(ss)
            sb.T = self.U
            self.step_groups[k] = sb
        keep = m._keep
        self.embedding = keep["embedding"].rebatch(self.U)
        self.dev_engram = keep["dev_engram"]
        self.dec = DSV41Decoder(md, built_b, self.embedding, m.head, self.dev_engram, step_states=self.step_groups)
        self.dec.mesh_config, self.dec.ccl = m.mc, m.ccl
        self.dec.samp = self.samp = m._make_sampler(self.U, plain=True)
        self.engram_ids = m.engram_ids
        self.engram_kin = m.engram_kin
        log(f"decode bucket U'={self.U} (batch {self.B}) objects built in {time.time() - t0:.1f} s")
