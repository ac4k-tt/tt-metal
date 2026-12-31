# SPDX-License-Identifier: Apache-2.0
"""Rank-local BF16 windows, e4m3 compressed histories and BFP8 index keys."""

import torch

import ttnn

from ...upstream.flash.tt.p_store import fp8_lut15, scatter_lut
from ...upstream.flash_d_p.tt.common import DRAM
from ...upstream.flash_d_p.tt.cores import to_rm
from ...upstream.flash_d_p.tt.page_copy import page_copy
from .tensors import replica, rows_of


class History:
    def __init__(self, mesh, capacity, cfg):
        self.mesh = mesh
        self.capacity = capacity
        self.cfg = cfg
        self.windows = {}
        self.tip = 0
        self.tail = None
        self.values = {}
        self.keys = {}
        self.lut = replica(mesh, fp8_lut15().reshape(1, 32768), ttnn.uint8, False)
        self._ranges = {}
        self._slides = {}

    def reset(self):
        self.tip = 0
        self.windows.clear()
        self.tail = None

    def reserve(self, layer):
        ratio = self.cfg.ratio(layer)
        size = max(1024, (self.capacity // ratio + 255) // 256 * 256)
        self.values[layer] = ttnn.empty(
            (1, 1, size, 512), dtype=ttnn.fp8_e4m3, device=self.mesh, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM
        )
        self.keys[layer] = ttnn.empty(
            (1, 1, size, 128), dtype=ttnn.bfloat8_b, device=self.mesh, layout=ttnn.TILE_LAYOUT, memory_config=DRAM
        )

    def window_ids(self, rows, has_prior):
        key = rows, has_prior
        if key not in self._slides:
            q = torch.arange(rows).reshape(-1, 1) + (128 if has_prior else 0)
            pos = (q - 127).clamp_min(0) + torch.arange(128)
            idx = torch.where(pos <= q, pos, -1).int().reshape(1, 1, rows, 128)
            self._slides[key] = replica(self.mesh, idx, ttnn.uint32, False)
        return self._slides[key]

    def append(self, layer, start, kv, key):
        ratio = self.cfg.ratio(layer)
        offset = start // ratio
        n = int(kv.shape[2])
        if n not in self._ranges:
            self._ranges[n] = replica(self.mesh, torch.arange(n, dtype=torch.int32)[None, :], ttnn.uint32, False)
        scatter_lut(self.values[layer], to_rm(kv, memory_config=DRAM), self._ranges[n], self.lut, base_offset=offset)
        tiled = ttnn.typecast(key, ttnn.bfloat8_b, memory_config=DRAM)
        page_copy(tiled, self.keys[layer], 0, offset // 32 * 4, n // 32 * 4)


class Batch:
    """A suffix only writes beyond its immutable prefix. Commit publishes all forty windows together."""

    def __init__(self, history, start, rows):
        if history.tip != start or rows % 128 or start + rows > history.capacity:
            raise ValueError("Prompt range must extend the resident prefix by whole window blocks")
        self.history = history
        self.start, self.rows = start, rows
        self.windows = {}
        self.query = None
        self.index = {}
        self.candidates = None
        self.window_ids = history.window_ids(rows, start != 0)

    def slide(self, layer, kv):
        current = to_rm(kv, memory_config=DRAM)
        self.windows[layer] = rows_of(current, self.rows - 128, 128)
        if self.start:
            return ttnn.concat([self.history.windows[layer], current], dim=2, memory_config=DRAM)
        return current

    def commit(self):
        if self.history.tip != self.start:
            raise RuntimeError("The cache advanced during this batch")
        self.history.windows = self.windows
        self.history.tip = self.start + self.rows
