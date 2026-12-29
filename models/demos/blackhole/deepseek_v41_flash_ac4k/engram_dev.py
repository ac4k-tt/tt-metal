# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import engram_dev as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.engram_dev import K, bf16, ctrl_width, i32

from .galaxy_topology import routed_num_links


class DevEngramRows(_tt.DevEngramRows):
    def __init__(self, tabs, T, n, ncores=96, hash_cores=64, mode=0, num_links=2):
        self.tabs, self.mesh, self.T, self.n = tabs, tabs.mesh, T, n
        self.mrows, self.mcols = tuple(self.mesh.shape)
        self.TTOT = T * self.mrows
        assert self.TTOT % n == 0 and self.T % n == 0
        self.UTOT = self.TTOT // n
        self.W, self.NL, self.H = tabs.W, tabs.NL, tabs.H
        self.CW = ctrl_width(self.TTOT, self.UTOT, self.W)
        self.NROWS = self.TTOT * self.NL * K
        self.mode = mode
        self.dp_links = min(num_links, routed_num_links(self.mesh, axis=0))
        self.tp_links = min(num_links, routed_num_links(self.mesh, axis=1))
        grid = self.mesh.compute_with_storage_grid_size()
        allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
        # hash: one instance per token (2 instances per core)
        self.h_inst = min(self.TTOT, 2 * hash_cores)
        self.h_per = -(-self.TTOT // self.h_inst)
        self.h_cores = allc[: -(-self.h_inst // 2)]
        # gather
        self.g_cores = allc[:ncores]
        self.g_inst = 2 * len(self.g_cores)
        self.g_per = -(-self.NROWS // self.g_inst)
        import os

        self.check = os.environ.get("DSV41_DEV_ENGRAM_CHECK") == "1"  # debug: persistent copy of the rows (spec_model compares them with the host path every round)
        self.dbg_rows = (
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.T, self.NL * K * 256]), bf16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            if self.check
            else None
        )
        self.ids = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.TTOT, 64]), i32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.part = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.NROWS, 256]), bf16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def rows(self, ctrl):
        """ctrl: the widened device ctrl of the block (this chip's shard [T, CW]) -> [1, 1, T, NL*K*256] bf16 row-major on every chip of mesh row r = the rows of the T tokens of mesh row r."""
        ids = self.hash(ctrl)
        part = self.gather(ids)
        topo = ttnn.Topology.Linear
        tiled = (self.T * self.NL * K) % 32 == 0  # tile layout combine: 98-138 us vs 360-660 us for the 512 B row-major pages (tests/test_engram_dev_comb.py)
        if tiled:
            part = ttnn.to_layout(part, ttnn.TILE_LAYOUT)
        rs = ttnn.reduce_scatter(part, dim=2, cluster_axis=0, num_links=self.dp_links, topology=topo)
        ar = ttnn.all_reduce(rs, cluster_axis=1, num_links=self.tp_links, topology=topo)
        if tiled:
            ar = ttnn.to_layout(ar, ttnn.ROW_MAJOR_LAYOUT)
        out = ttnn.reshape(ar, [1, 1, self.T, self.NL * K * 256])
        if self.check:
            ttnn.copy(out, self.dbg_rows)
        return out
