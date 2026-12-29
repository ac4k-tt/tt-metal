# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.apc_paged_model import GRID as GRID
from models.demos.blackhole.deepseek_v41_flash.tt.apc_paged_model import enabled as enabled


class PagedApc(_tt.PagedApc):
    def init_d2d(self):
        """DSV41_XROW_D2D=1: the persistent buffers of the device-to-device copy + its programs (p2p of every row pair, gather / scatter / slot_copy), BEFORE the first trace capture (called at the end of
        ``DSV41Model.apc_paged_build``); idempotent, no-op when off / without cross-row hits"""
        from . import xrow_d2d as XD

        if self.d2d is not None or self.ks is None or not self.idx.xrow or not XD.enabled():
            return
        self.d2d = XD.XrowD2D(
            self.model, self.ks if XD.keys_enabled() else None, self.hs if XD.halos_enabled() else None
        )
        self.log(f"APC paged: cross-row d2d buffers allocated, programs warmed in {self.d2d.warm():.1f} s")
