# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as PO
from models.demos.blackhole.deepseek_v41_flash.tt import xrow_d2d as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.xrow_d2d import CH
from models.demos.blackhole.deepseek_v41_flash.tt.xrow_d2d import enabled as enabled
from models.demos.blackhole.deepseek_v41_flash.tt.xrow_d2d import halos_enabled as halos_enabled
from models.demos.blackhole.deepseek_v41_flash.tt.xrow_d2d import keys_enabled as keys_enabled


class XrowD2D(_tt.XrowD2D):
    def _gather_rows(self, tensor):

        from .ops.collectives import gather

        return gather(tensor, dim=0, cluster_axis=0)

    def _xfer(self, src, dst, sri, dr, inter):
        """move the donor row's shard of ``src`` to the receiving row -> (tensor to read on the receiving row, block offset of the donor row's data in it, tensor to free after its last use or None)"""
        if self.mode == "p2p":
            self.p2p(src, dst, sri, dr, inter)
            return dst, 0, None
        full = self._gather_rows(src)  # [rows * K, ...]: row r's shard at block r
        return full, sri * int(src.shape[0]), full

    def _latent_chunk(self, sri, dr, src_ids, dst_ids):
        """one chunk (<= CH rows; None = all SKIP: warm-up); -> tensors to free after the next synchronize"""
        pool = self.m.pool
        e = torch.zeros(0, dtype=torch.long)
        d_s = self._ids(None if src_ids is None else sri, e if src_ids is None else src_ids)
        PO.paged_gather_rows(pool.pool, ttnn.reshape(d_s, [1, CH]), out=self.G)
        if self.mode == "p2p":
            self.p2p(self.G, self.OUT, sri, dr, self.INT)
            d_d = self._ids(None if dst_ids is None else dr, e if dst_ids is None else dst_ids)
            PO.paged_scatter_rows(pool.pool, self.OUT, d_d)
            return [d_s, d_d]
        full = self._gather_rows(self.G)  # [rows, 1, CH, 512]
        full = ttnn.reshape(full, [1, 1, self.rows * CH, PO.HEAD_DIM])
        d_d = self._ids(None if dst_ids is None else dr, e if dst_ids is None else dst_ids, self.rows * CH, sri * CH)
        PO.paged_scatter_rows(pool.pool, full, d_d)
        ttnn.deallocate(full)  # (enqueued behind the scatter, same queue)
        return [d_s, d_d]
