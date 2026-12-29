# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import indexer as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import (
    DIM,
    HEADS,
    SELECT_CONCAT_BYTES,
    TOPK,
    _cs_consts,
    _pair_swap_matrix,
    canonical_ids,
    mask_scores,
    rope_rows,
)


class DSV41DecodeIndexer(_tt.DSV41DecodeIndexer):
    def __init__(
        self,
        mesh_device,
        w: dict,
        freqs_cis,
        users_per_row=4,
        n_alloc=2080,
        ratio=2,
        topk=TOPK,
        key_dtype=ttnn.bfloat16,
        q_dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        backend="fused",
        k_chunk=128,
        head_group=0,
        fp4_q=False,
        colshard=False,
        mesh_config=None,
        ccl=None,
    ):
        """``w``: ``wq_b`` [4096, 1280] and ``weights_proj`` [32, 5120] (dequantised bf16 [out, in]); ``freqs_cis``: complex RoPE table of the layer.
        ``n_alloc``: allocated key length per user (multiple of 32, >= max entries + 32: row 0 of the query tile may only see keys <= n_alloc - 32).
        ``colshard``: the key slab is sharded over the mesh columns by an entry interleave (entry e on column e % cols, slot e // cols; ``n_alloc`` is then rounded up to a multiple of 32 * cols and
        ``self.n_alloc`` is the LOCAL length, ``self.n_global`` the full one); needs the matmul backend and ``mesh_config`` / ``ccl`` (the candidate all_gather). Layout and selection: tt/indexer_colshard.py.
        """
        assert n_alloc % 32 == 0 and topk % 16 == 0
        self.md, self.T, self.ratio, self.topk = mesh_device, users_per_row, ratio, topk
        self.rows, self.cols = tuple(mesh_device.shape)
        self.B = self.rows * self.T
        self.candidates = w.get("candidates")
        self.cs = bool(colshard)
        self.n_global = n_alloc
        if self.cs:
            assert backend == "matmul", "the column-sharded key slab is scored with the matmul backend"
            assert mesh_config is not None and ccl is not None
            n_alloc = -(-n_alloc // (32 * self.cols)) * (32 * self.cols)
            self.n_global = n_alloc
            n_alloc //= self.cols
        self.mc, self.ccl = mesh_config, ccl
        self.head_pos = int(
            os.environ.get("DSV41_IDX_CS_HEAD", "32768")
        )  # position buckets up to this score the replicated head slab (the sharded select has a fixed ~0.5 ms cost per layer)
        self.n_head = min(self.n_global, -(-(self.head_pos // ratio + 32) // 32) * 32) if self.cs else 0
        self.n_alloc, self.key_dtype, self.q_dtype, self.backend, self.fp4_q = (
            n_alloc,
            key_dtype,
            q_dtype,
            backend,
            fp4_q,
        )
        self.freqs_cis = freqs_cis
        md = mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t, dtype=ttnn.bfloat16: ttnn.from_torch(
            t.contiguous(),
            device=md,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self._up = up
        scale = DIM**-0.5 * HEADS**-0.5
        self.wq_b = up(w["wq_b"].T.reshape(1, 1, -1, HEADS * DIM).float(), weight_dtype)
        self.wproj = up((w["weights_proj"].T.float() * scale).reshape(1, 1, -1, HEADS))
        self.P = up(_pair_swap_matrix().reshape(1, 1, DIM, DIM))
        self.ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.cfg = ttnn.IndexerScoreProgramConfig(
            q_chunk_size=32, k_chunk_size=min(k_chunk, n_alloc), head_group_size=head_group
        )
        self.k_cache = None
        self.dense = False  # positions so small that every valid entry is selected: the attention reads all entries and the indexer only keeps appending keys (``set_pos_bucket``)
        self.nb = None  # scored key length of the traces being captured (position bucket, see ``set_pos_bucket``); None = the whole slab

    def step_inputs(self, positions: torch.Tensor, st=None):
        """positions [B] (decode position of every user, row-major). The valid length is shared: all users must have the same position."""
        p = int(positions[0])
        assert bool((positions == p).all()), "one valid_length_tensor per call: all users share the position"
        C, S = rope_rows(self.freqs_cis, positions)
        rs = ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols))
        host = lambda t, dtype, layout: ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, mesh_mapper=rs)
        vals = {
            "C": host(C.reshape(self.B, 1, 1, DIM).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "S": host(S.reshape(self.B, 1, 1, DIM).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        }
        if self.candidates:
            vals["pos"] = host(positions.to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        st = {} if st is None else st
        for k, v in vals.items():
            if k in st:
                ttnn.copy_host_to_device_tensor(v, st[k])
            else:
                st[k] = ttnn.to_device(v, self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        n_valid = max(
            (p + 1) // self.ratio, self.topk
        )  # topk_large_indices needs valid_length >= k (entries < topk: see docs)
        vl = ttnn.from_torch(
            torch.full((1, 1, 1, 1), n_valid, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )
        if "valid" in st:
            ttnn.copy_host_to_device_tensor(vl, st["valid"])
        else:
            st["valid"] = ttnn.to_device(vl, self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return st

    @staticmethod
    def _fp4_fused_q(q):
        """fp4 simulation of a bf16 tile tensor q [R,1,32,128] with ONE fused generic_op (tt/pf_fp4.py, bit-identical to the 27-op chain of ``_fp4_blocks``: 75-80 us -> 12.7 us).
        DSV41_IDX_FP4=chain restores the op chain."""
        from .ops import pf_fp4

        return pf_fp4.fp4_fused(q, out_l1=os.environ.get("DSV41_OL_QL1", "0") == "1")

    @staticmethod
    def _fp4_fused_rows(k):
        """fp4 simulation of a bf16 tile tensor k [1,1,R,128] (R key rows, R < 32 is tile padded): pad to whole tiles, fused op, slice back."""
        from .ops import pf_fp4

        R = int(k.shape[-2])
        Rp = -(-R // 32) * 32
        if Rp != R:
            k = ttnn.pad(k, [(0, 0), (0, 0), (0, Rp - R), (0, 0)], 0.0)
        out = pf_fp4.fp4_fused(k)
        return out if Rp == R else ttnn.slice(out, [0, 0, 0, 0], [1, 1, R, int(k.shape[-1])])

    @staticmethod
    def _fp4_blocks(x):
        """Per-32 FP4 quantise-dequantise. Two-row TP8 uses the checkpoint's half-even rounding.
        The official profile keeps the release's half-away-from-zero rounding.
        """
        amax = ttnn.max(ttnn.abs(x), dim=-1, keepdim=True)
        scale = ttnn.exp2(ttnn.ceil(ttnn.log2(ttnn.multiply(ttnn.clamp(amax, min=6 * 2.0**-126), 1.0 / 6.0))))
        y = ttnn.clamp(ttnn.divide(x, scale), min=-6.0, max=6.0)
        mag = ttnn.abs(y)
        step = ttnn.add(ttnn.multiply(ttnn.ge(mag, 2.0), 0.5), ttnn.add(ttnn.multiply(ttnn.ge(mag, 4.0), 1.0), 0.5))
        r = ttnn.round(ttnn.divide(y, step))
        return ttnn.multiply(ttnn.multiply(r, step), scale)

    def _candidate_scores(self, scores, st, user=None):
        if not self.candidates:
            return scores
        cols = self.cols if self.cs and not self.head_mode else 1
        width = int(scores.shape[-1])
        if width * cols <= self.candidates[1] * self.candidates[2]:
            return scores
        from .ops.index_candidates import candidate_scores

        positions = st["pos"]
        if user is not None:
            positions = ttnn.slice(ttnn.reshape(positions, [-1]), [user], [user + 1])
        positions = ttnn.reshape(positions, [1, 1, int(positions.volume()), 1])
        positions = ttnn.typecast(ttnn.to_layout(positions, ttnn.TILE_LAYOUT), ttnn.float32)
        valid = ttnn.floor(ttnn.multiply(ttnn.add(positions, 1.0), 1.0 / self.ratio))
        if cols > 1:
            global_ids = _cs_consts(self.md, self.n_alloc)["gid"]
            if width != self.n_alloc:
                global_ids = ttnn.slice(global_ids, [0, 0, 0, 0], [1, 1, 1, width])
        else:
            global_ids = self._arange_for(width)
        return candidate_scores(
            scores,
            self.candidates,
            st,
            ("candidate_blocks", user),
            ttnn.subtract(valid, 1.0),
            cols=cols,
            mc=self.mc if cols > 1 else None,
            ccl=self.ccl,
            valid=valid,
            key_positions=global_ids,
        )

    def select(self, scores, st):
        """top-``topk`` entry ids: uint32 [U,1,1,topk] (descending score, 0xFFFFFFFF where fewer valid entries), ONE ``topk_large_indices`` call
        for all users (rows are ranked in parallel, so the cost is that of one user): fused backend concatenates row 0 (the query row) of every
        user's score tile. ``st["valid"]``: valid length (device tensor, the batch maximum); ``st["nvalid"]`` (optional, float32 [U,1,1,1] tile): per-user valid entry counts -> per-user masking (ragged batches).
        """
        if self.cs and not self.head_mode:
            from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import _cs_fast

            ids = self._cs_select(self._candidate_scores(scores, st), st)
            return ids if _cs_fast() else canonical_ids(ids)  # (the fast merge returns the ids ascending already)
        if self.backend == "fused":
            rows = [ttnn.slice(s, [0, 0, 0, 0], [1, 1, 1, self.n_alloc]) for s in scores]
            if len(rows) > 1 and len(rows) * self.n_alloc * 2 >= SELECT_CONCAT_BYTES:
                # long context, U > 1 users per mesh row: concatenating the users' score rows needs a circular buffer larger than the L1 of a core (2 MiB at 2 x 262144 slots,
                # 1 M context at B = 8): rank every user's row on its own and concatenate the (tiny) ids. Same ids, one topk call per user.
                ids = []
                for u, row in enumerate(rows):
                    if "nvalid" in st:
                        ar = self._arange_for(self.n_score)
                        keep = ttnn.lt(ar, ttnn.slice(st["nvalid"], [u, 0, 0, 0], [u + 1, 1, 1, 1]))
                        masked = ttnn.where(
                            keep, ttnn.typecast(ttnn.to_layout(row, ttnn.TILE_LAYOUT), ttnn.float32), -1e30
                        )
                        row = ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
                    row = self._candidate_scores(row, st, user=u)
                    ids.append(ttnn.experimental.topk_large_indices(row, k=self.topk, valid_length_tensor=st["valid"]))
                return canonical_ids(ttnn.concat(ids, dim=0), max_id=self.n_score)
            scores = rows[0] if len(rows) == 1 else ttnn.concat(rows, dim=0)  # [U,1,1,T] row-major
        if (
            "nvalid" in st
        ):  # ragged batch: entries >= the user's own valid count must never be ranked (the shared valid length is the batch maximum)
            scores = mask_scores(scores, st["nvalid"], self._arange_for(self.n_score))
        scores = self._candidate_scores(scores, st)
        ids = ttnn.experimental.topk_large_indices(scores, k=self.topk, valid_length_tensor=st["valid"])
        ids = ids if ids.shape[0] == scores.shape[0] else ttnn.reshape(ids, [scores.shape[0], 1, 1, self.topk])
        return canonical_ids(ids, max_id=int(scores.shape[-1]))
