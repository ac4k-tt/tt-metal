# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from functools import cache
from types import SimpleNamespace

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import engram as _tt

from .config import profile


class DSV41DeviceEngram(_tt.DSV41DeviceEngram):
    def __init__(self, mesh_device, layer_id, shards=None, *args, **kwargs):
        self.prefill_gate = None
        if shards is None or not profile().adaptive_prefill:
            super().__init__(mesh_device, layer_id, shards, *args, **kwargs)
            return
        # The release uses q and k three times to prepare its unscaled and
        # scaled gate layouts. P needs the unscaled inputs for its own packing.
        get = cache(shards.get)
        super().__init__(mesh_device, layer_id, SimpleNamespace(get=get), *args, **kwargs)
        prefix = f"layers.{layer_id}.engram."
        self.prefill_gate = get(prefix + "q_weight").float(), get(prefix + "k_weight").float()
        get.cache_clear()

    def forward_v2_own(self, x, rows):
        """Column-split Engram: ``x`` [T,1,hc,D] is THIS column's own chunk, ``rows`` [1,1,n*T,Kin] the rows of the n = #columns chunks of the group
        (chunk j of the group belongs to column j; replicated on every device). The kv projection is sharded over the columns, so ONE matmul over all
        n*T tokens gives each column its 1/n slice of every chunk's kv; an all_to_all (hidden shards -> own tokens) hands every column the FULL kv of
        its own chunk, and the gating runs on the own T tokens only. Same maths as ``forward_v2`` on the gathered chunks (bit-identical), without the
        all_gather of x, the n separate calls and the reduce_scatter of the n identical copies."""
        kv = self._kv_mm(rows)  # [1,1,n*T,(hc+1)D/n]
        kv = ttnn.experimental.all_to_all_async_generic(
            kv, in_dim=3, out_dim=2, num_links=self.ccl.num_links, topology=self.ccl.topology, cluster_axis=1
        )  # [1,1,T,(hc+1)D]
        return self._gate_matmul(x, kv)

    def forward_v2_own_pk(self, xp, rows):
        """``forward_v2_own`` on the PACKED stream layout (DSV41_PF_ENGRAM_PK=1, default OFF; cores-for-prefill): ``xp`` [1,1,T,hc*D] fp32 (stream i at columns [i*D, (i+1)*D), the layout of
        tt/mhc_packed.py) -> the same layout. The 4 streams are split / joined by TILE-ALIGNED column slices (no row-major round trip, no 4-rows-in-a-32-row-tile padding): the gate runs on
        the rows in stream-major order [1,1,hc*T,D], every reduction is still over one row's D elements, so the values are those of ``forward_v2_own``.
        """
        kv = self._kv_mm(rows)  # [1,1,n*T,(hc+1)D/n]
        kv = ttnn.experimental.all_to_all_async_generic(
            kv, in_dim=3, out_dim=2, num_links=self.ccl.num_links, topology=self.ccl.topology, cluster_axis=1
        )  # [1,1,T,(hc+1)D]
        return self._gate_packed(xp, kv)
