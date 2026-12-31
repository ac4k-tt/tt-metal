# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host sharding and device storage for Engram row and scale tables."""

import time

import torch
import ttnn

u8 = ttnn.uint8
K = 24  # ids per (user, layer)


def rows_per_chip(num_rows, n_chips=32):
    """Rows per chip, rounded up to a multiple of 8 so every chip's scale slice is a whole number of 64 B pages and every
    chip's slice of the checkpoint is contiguous + page aligned (the host shards can then be zero-copy memmap views)."""
    return -(-num_rows // (n_chips * 8)) * 8


def alloc_table(mesh, rpc):
    """Per-chip device tensors (uninitialised): rows [rpc,256] u8, scales [ceil(rpc/8),64] u8 (DRAM interleaved)."""
    mk = lambda shape: ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), u8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    return mk([rpc, 256]), mk([-(-rpc // 8), 64])


def shard_host(table, chip, rpc):
    """Host tensors (rows [rpc,256] u8, scales [rpc/8,64] u8) for chip's rows of a _MappedTable. Zero-copy views of the
    memory-mapped checkpoint unless the chip's range is ragged (last chip): then a zero-padded copy."""
    n = table.w.shape[0]
    a, b = min(chip * rpc, n), min((chip + 1) * rpc, n)
    if b - a == rpc:
        w, s = table.w[a:b].view(torch.uint8), table.s[a:b].view(torch.uint8).reshape(-1, 64)
    else:
        w = torch.zeros((rpc, 256), dtype=torch.uint8)
        w[: b - a] = table.w[a:b].view(torch.uint8)
        s = torch.zeros(rpc * 8, dtype=torch.uint8)
        s[: (b - a) * 8] = table.s[a:b].view(torch.uint8).reshape(-1)
        s = s.reshape(-1, 64)
    h = lambda t: ttnn.from_torch(t, dtype=u8, layout=ttnn.ROW_MAJOR_LAYOUT)
    return h(w), h(s)


def load_table(mesh, dev_rows, dev_scales, table, rpc, chips=None):
    """Stream the shards of `table` (a _MappedTable) into the per-chip device tensors: one host-shard list over the mesh, so
    ONE write fills every chip (copy_host_to_device_tensor on a single get_device_tensors() view writes ALL chips).
    chips = iterable of chips to really load (others get a copy of chip chips[0]'s shard: reduced-table test); None = all.
    Returns (host_build_s, device_write_s)."""
    n = mesh.get_num_devices()
    chips = list(range(n)) if chips is None else list(chips)
    t0 = time.perf_counter()
    built = {c: shard_host(table, c, rpc) for c in chips}
    hw = [built.get(c, built[chips[0]])[0] for c in range(n)]
    hs = [built.get(c, built[chips[0]])[1] for c in range(n)]
    t1 = time.perf_counter()
    for host, dev in ((hw, dev_rows), (hs, dev_scales)):
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(host, mesh.shape), dev)
    ttnn.synchronize_device(mesh)
    return t1 - t0, time.perf_counter() - t1
