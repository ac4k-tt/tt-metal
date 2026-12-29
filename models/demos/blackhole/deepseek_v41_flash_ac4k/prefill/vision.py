# SPDX-License-Identifier: Apache-2.0
"""P-only image overrides with a persistent router mask per EP4 chunk size."""

import copy
import os
import time

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver
from models.demos.deepseek_v41_flash_d_p.tt import vision_p


class Ac4kVisionP(vision_p.VisionP):
    """Keep the released embedding and Engram paths, with one mask row per local token."""

    def _alloc(self):
        # Select the row-mask path before VisionP.install registers the runtime.
        # This also skips the released block's fused-head selector and class hook.
        self.head = False
        self._dirty_vl = set()
        super()._alloc()

    def _host(self, t, dtype, layout, dims):
        # Both allocation and the device-tower path use this mapping. Each TP
        # rank owns a contiguous slice of its SP group's image positions.
        if dtype == self.ttnn.float32 and dims == (0, None) and t.ndim == 4 and t.shape[1] == t.shape[3] == 1:
            dims = (0, 2)
        return super()._host(t, dtype, layout, dims)

    def _upload_job(self, vc, free_ev):
        # The override buffers are reusable after embedding, while the router
        # reads the same mask through the last layer. Let the worker prefetch
        # only the override buffers, without changing the main thread's mode.
        worker = copy.copy(self)
        worker.head = True
        result = vision_p.VisionP._upload_job(worker, vc, free_ev)
        self.t_job = worker.t_job
        return result

    def begin(self, vc, start, n=None):
        n = int(n or self.model.chunk)
        super().begin(vc, start, n)
        width = n // self.sp
        if self.cur is None and width not in self._dirty_vl:
            return
        if self.cur is not None:
            self._dirty_vl.add(width)
            if self.path == "device":
                return  # VisionP.begin already wrote the sharded mask on CQ0.
        # Order writes on CQ0 after any previous trace using this chunk size.
        t0 = time.perf_counter()
        mask = vc.mask if self.cur is not None else torch.zeros(n, dtype=torch.bool)
        ttnn = self.ttnn
        host = self._host(vision_p.vl_rows(mask, self.sp, width), ttnn.float32, ttnn.TILE_LAYOUT, (0, 2))
        ttnn.copy_host_to_device_tensor(host, self.vl[width])
        if self.cur is None:
            self._dirty_vl.discard(width)
        self.t_upload += time.perf_counter() - t0

    def vl_for(self, rows: int):
        # Text-only capture must bind the same buffer as image replay.
        return self.vl.get(rows * self.tp)


def vision_install_hook(cap, log=None):
    """Install the EP4 adapter before the P runtime compiles either chunk size."""
    if not vision_p.on() or os.environ.get("DSV41_VISION", "0") != "1":
        return None

    def install(runtime):
        return Ac4kVisionP.install(runtime, chunk_sizes=list(cap.sizes), log=log or pone_driver.gen_log)

    return install
