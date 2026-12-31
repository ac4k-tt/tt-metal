# SPDX-License-Identifier: Apache-2.0
"""Single-request attention on each chip. The physical mesh does not partition the sequence."""

import ttnn

from ...ops.buffers import circular_buffer
from ...ops.moe.ep32.program import DIR, buffer
from ...ops.prefill_gather.pages import transfer
from ...upstream.flash_d_p.tt.common import DRAM, attn_compute_config
from ...upstream.flash_d_p.tt.cores import max_grid, mm_cores
from ...upstream.flash_d_p.tt.indexer import TtIndexer, topk_large_indices
from .tensors import rows_of


def _select_keys(scores, count, query, full_rows):
    """Preserve the fork's core-pair tie ordering for the last rows.

    The operator puts the remaining rows on pairs of cores only if
    the grid has room for twice that remainder. Aligned whole rows
    stay on the whole-row path even for different per-rank lengths.
    """
    width, keys = scores.shape[-2], scores.shape[-1]
    if query is None:
        return topk_large_indices(scores, k=count, valid_length=keys)
    grid = mm_cores(scores)
    cores = grid.num_cores() if grid is not None else 120
    tail = full_rows % cores
    paired = tail if tail * 2 <= cores else 0
    height = ((width + cores - 1) // cores) * cores + paired
    if height == width:
        return topk_large_indices(scores, k=count, valid_length=keys)

    def move(t, restore):
        target = buffer(t.device(), (1, 1, width if restore else height, t.shape[-1]), t.dtype)
        size = int(t.shape[-1] * t.element_size())
        step = min(8192, size & -size)
        transfer(
            "topk_rows", [t, target, query.positions], (width, full_rows, height, size, int(restore)), 9 * step // 64
        )
        return target

    aligned = move(scores, False)
    return move(topk_large_indices(aligned, k=count, valid_length=keys), True)


def visible(score, start, ratio, mode, candidates, *, query=None, full_rows=None):
    m, t = map(int, tuple(score.shape)[2:])
    blocks = buffer(score.device(), (1, 1, m, t // 8), ttnn.bfloat16) if mode == 1 else score
    selected = candidates if mode == 2 else score
    io = [score, blocks, selected]
    if query is not None:
        io.append(query.positions)
    # The two data-movement RISC-Vs handle disjoint sets of queries.
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    rt = ttnn.RuntimeArgs()
    for i in range(120):
        rt[i % 12][i // 12] = [i]
    ct = [120, m, t, ratio, mode, start, *(a for v in io for a in ttnn.TensorAccessorArgs(v).get_compile_time_args())]
    common = [v.buffer_address() for v in io]
    mem = 8192 + 64 if mode == 0 else 2 * t + t // 4 + 8192
    cbs = [circular_buffer(cores, k, mem // 64, 64, ttnn.uint32) for k in range(2)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(DIR / "visible_read.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            config=cfg,
            compile_time_args=ct,
            common_runtime_args=common,
            runtime_args=rt,
            defines=[("PRIVATE_CB", str(idx))] + ([("QUERY_OFFSETS", "1")] if query is not None else []),
        )
        for idx, cfg in enumerate([ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()])
    ]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    if mode == 1:
        return _select_keys(blocks, 2048, query, full_rows)
    return candidates


class Index(TtIndexer):
    """Use the same gate, low-bit query, score and top-K implementations without an SP ring."""

    def __init__(self, mesh, cfg, i, angles, wq_b, wproj):
        self.mesh, self.rope = mesh, angles
        self.cfg, self.layer = cfg, i
        self.nh, self.hd, self.rd = cfg.index_heads, cfg.index_dim, cfg.rope_dim
        self.topk = cfg.index_topk
        self.ratio = cfg.ratio(i)
        self.full_rows = self.q_bfp4 = self.stock = True
        self.lowbit_host = False
        self.ckc = attn_compute_config(mesh)
        self.wq_b = wq_b
        self.wproj = wproj
        grid = max_grid(mesh)
        self.score_cfg = ttnn.bringup.IndexerScoreProgramConfig(
            q_chunk_size=64,
            k_chunk_size=32,
            head_group_size=0,
            max_grid_x=grid.x if grid else 0,
            max_grid_y=grid.y if grid else 0,
        )

    def select(self, x, qr, batch, source):
        self.sq = self.chunk = batch.rows
        q = self.query(qr, batch.start)
        w = self.gates(x)
        live = batch.query
        origin = batch.start
        if live is not None:
            q, w = live.select(q), live.select(w)
            # Use the last possible start here. visible applies the actual
            # causal boundary on each chip before selecting any indices.
            origin += batch.rows - live.rows
        if q.dtype != ttnn.bfloat4_b:
            q = ttnn.typecast(q, ttnn.bfloat4_b, memory_config=DRAM)
        valid = (batch.start + batch.rows) // self.ratio
        width = max(1024, (valid + 255) // 256 * 256)
        keys = rows_of(batch.history.keys[source], 0, width)
        scores = ttnn.bringup.indexer_score_dsa(
            q,
            keys,
            w,
            chunk_start_idx=origin,
            key_compression_ratio=self.ratio,
            program_config=self.score_cfg,
            compute_kernel_config=self.ckc,
            kv_len=width,
        )
        mode = 0
        if valid > self.cfg.cand_block * self.cfg.cand_topk_blocks:
            if self.cfg.is_cand_source(self.layer):
                mode = 1
            elif self.cfg.uses_candidates(self.layer):
                mode = 2
        candidates = batch.candidates
        if mode == 2 and live is not None:
            candidates = live.select(candidates)
        selected = visible(scores, batch.start, self.ratio, mode, candidates, query=live, full_rows=batch.rows)
        if mode == 1:
            batch.candidates = selected if live is None else live.scatter_indices(selected, batch.rows)
        top = _select_keys(scores, self.topk, live, batch.rows)
        window = batch.window_ids if live is None else live.select(batch.window_ids)
        result = ttnn.concat([window, top], dim=-1, memory_config=DRAM)
        return result if live is None else live.scatter_indices(result, batch.rows)


class Attention:
    def __init__(self, mesh, cfg, i, angles, qa, kv, proj, compress, index):
        self.layer = i
        self.source = cfg.kv_source_of(i)
        self.index_source = cfg.index_source_of(i)
        self.angles = angles
        self.mesh = mesh
        self.qa = qa
        self.kv = kv
        self.proj = proj
        self.compress = compress
        self.index = index

    def append(self, x, batch):
        c = self.compress
        projection = c._mm(x, c.proj_w, dtype=ttnn.float32)
        pooled = c._pool(projection) if c.ratio == 2 else projection
        latent = c.norm(pooled)
        kv, key = c._rope_stock(latent, *c.rope.current)
        batch.history.append(self.layer, batch.start, kv, key)

    def __call__(self, x, batch):
        if self.compress is not None:
            self.append(x, batch)
        qr, projection = self.qa.with_proj(x)
        window = batch.slide(self.layer, self.kv.from_proj(projection, batch.start))
        if self.index is not None:
            batch.index[self.layer] = self.index.select(x, qr, batch, self.source)
        a = self.proj
        live = batch.query
        rotary = self.angles.current
        if live is not None:
            # Keep the absolute phase and every key. Only the independent
            # query rows and their projections can shrink.
            qr = live.select(qr)
            rotary = tuple(live.select(t) for t in rotary)
        q = a._q(qr, *rotary)
        if self.source is None:
            index = batch.window_ids
            kv = window
            window = None
        else:
            kv, index = batch.history.values[self.source], batch.index[self.index_source]
        if live is not None:
            index = live.select(index)
        out = a._sdpa(q, kv, index, window=window)
        result = a._out(out, *rotary)
        return result if live is None else live.restore(x, result)
