# SPDX-License-Identifier: Apache-2.0
"""Device-resident Verify phrase tables for the logical DP4 x TP8 mesh."""

from pathlib import Path

import numpy as np
import torch
import ttnn

from ...config import residual_rows
from ...galaxy_topology import routed_num_links
from ...ops import collectives
from ...ops.buffers import circular_buffer
from . import row_wire

HERE = Path(__file__).parent
DRAM = ttnn.DRAM_MEMORY_CONFIG
ROW = ttnn.ROW_MAJOR_LAYOUT


def allocate(md, shape, dtype, layout=ROW):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, DRAM)


def ranges(offsets, primes):
    """Per-column consecutive three-head ranges, each split over the four DP groups."""
    sizes = primes.reshape(-1)
    if sizes.numel() != 24 or offsets.tolist() != [0, *sizes.cumsum(0).tolist()[:-1]]:
        raise ValueError("Expected 24 consecutive hash heads")
    boundaries = [*offsets[::3].tolist(), int(sizes.sum())]
    stride = ((max(b - a for a, b in zip(boundaries, boundaries[1:])) + 31) // 32) * 8
    result = []
    for row in range(4):
        for col in range(8):
            lo = boundaries[col] + row * stride
            end = min(lo + stride, boundaries[col + 1])
            # Last chip reads from a backed slice, never from padding after the checkpoint.
            physical = min(lo, boundaries[-1] - stride)
            if lo >= end:
                raise ValueError("Engram head ranges cannot be divided into four shards")
            result.append((lo, end - lo, physical))
    return stride, result


class DeviceTables:
    """Model-owned, independent of Verify capacity. Slice the existing host tables once.

    Logical rank (g,c) holds DP partition g of heads 3*c..3*c+2 in both layers.
    The two FP8 arrays use 256-byte rows and 64-byte scale pages as in DevEngramTables.
    """

    def __init__(self, md):
        self.mesh = md
        self.tables = []

    def load(self, host):
        """Bind both layers before the first Verify compile, outside trace capture."""
        md = self.mesh
        if tuple(md.shape) != (4, 8):
            raise ValueError("Device Engram requires DP4 x TP8")
        state = host.engram.hash
        if [host.engram.mods[i].layer_hash_index for i in (1, 14)] != [0, 1]:
            raise ValueError("Expected Engram layers 1 and 14 in checkpoint order")
        vocab = state.token_map.numel()
        if vocab < 129280 or state.multipliers.shape != (2, 4) or state.primes.shape != (2, 3, 8):
            raise ValueError("Expected the 1214 compressed vocabulary and 2/3/4-gram parameters")
        token_map = torch.zeros(((vocab + 15) // 16, 16), dtype=torch.int32)
        token_map.flatten()[:vocab].copy_(state.token_map)
        self.token_map = ttnn.from_torch(
            token_map,
            dtype=ttnn.int32,
            layout=ROW,
            device=md,
            memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        self.strides = []
        params = torch.zeros((32, 2, 32), dtype=torch.int64)
        for layer, lid in enumerate((1, 14)):
            tab = host.tables[lid]
            primes = state.primes[layer].flatten()
            offsets = state.offsets[layer]
            stride, shards = ranges(offsets, primes)
            size = int(primes.sum())
            if tab.w.shape != (size, 256) or tab.s.shape != (size, 8):
                raise ValueError(f"Unexpected Engram shard geometry for L{lid}")
            if tab.w.dtype != torch.float8_e4m3fn or tab.s.dtype != torch.float8_e8m0fnu:
                raise ValueError("Expected E4M3 weights and E8M0 scales")
            # All finite E4M3 values under these scales map to the lossless
            # exponent interval used by VerifyEngram's nine-bit decoder.
            lo, hi = torch.aminmax(tab.s.view(torch.uint8))
            if int(lo) < 114 or int(hi) > 127:
                raise ValueError("Engram scale outside lossless encoding range")
            if int(state.multipliers[layer].max()) * max(int(state.token_map.max()), state.pad_id) >= 1 << 63:
                raise ValueError("Expected positive int64 hash products")
            self.strides.append(stride)
            weights = allocate(md, [stride, 256], ttnn.uint8)
            scales = allocate(md, [stride // 8, 64], ttnn.uint8)
            self.tables.append((weights, scales))
            # Each chip gets two 128-byte records. Index 0 is the padding
            # code, 1..3 describe ownership, 4..11 are the four 64-bit
            # multipliers, then three primes, offsets and the source bias.
            for rank, (lo, count, physical) in enumerate(shards):
                row = params[rank, layer]
                start = (rank % 8) * 3
                row[:4] = torch.tensor([state.pad_id, start, lo, count])
                row[4:12:2] = state.multipliers[layer] & 0xFFFFFFFF
                row[5:12:2] = state.multipliers[layer] >> 32
                row[12:15] = primes[start : start + 3]
                row[16:19] = offsets[start : start + 3]
                row[19] = lo - physical
            for src, dst, width in ((tab.w, weights, 256), (tab.s, scales, 64)):
                views = [
                    ttnn.from_torch(
                        src[p : p + stride].view(torch.uint8).reshape(-1, width), dtype=ttnn.uint8, layout=ROW
                    )
                    for _, _, p in shards
                ]
                ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(views, md.shape), dst)
                ttnn.synchronize_device(md)
        self.params = ttnn.from_torch(
            params.int().view(64, 32),
            dtype=ttnn.int32,
            layout=ROW,
            device=md,
            memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
        )


def stage_history(packed, counts, history, *, compressed):
    """Append the fixed-size token records to the existing Verify control upload."""
    ctrl = packed.numpy().reshape(4, -1, 32)
    t = ctrl.shape[1]
    b = 4 * (t // 6)
    # Row 1 and 2 retain VerifyL0 token/position metadata. Rows 3..6
    # (B16: 3..10) carry two slot records per page on every DP group.
    # The device computes the token map, hash and lookup from these records.
    records = ctrl[:, 3 : 3 + b // 2].reshape(4, b, 16)
    records[:, :, :6] = ctrl[:, 1, 8 : 8 + t].reshape(b, 6)
    records[:, :, 6:9] = np.asarray(history).reshape(b, 3)
    records[:, :, 9] = np.asarray(counts).reshape(b)
    records[:, :, 10] = ctrl[:, 2, 8 : 8 + t : 6].reshape(b)
    records[:, :, 11] = int(compressed)
    records[:, :, 12] = ctrl[:, 1, 1:2]


def _kernel(name, grid, cores, io, config, args):
    rt = ttnn.RuntimeArgs()
    for i in range(cores):
        rt[i % 12][i // 12] = [i]
    return ttnn.KernelDescriptor(
        kernel_source=str(HERE / name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        runtime_args=rt,
        config=config,
        compile_time_args=[*args, *(word for t in io for word in ttnn.TensorAccessorArgs(t).get_compile_time_args())],
        common_runtime_args=[t.buffer_address() for t in io],
    )


class DeviceRows:
    """Prepare both Engram inputs in the one service-wide Verify trace.

    Each column produces six 256-element faces per token. The DP reduction
    restores one group's rows, then the TP gather joins three heads per
    layer from each column directly into the consumer's physical layout.
    """

    def __init__(self, tables, t, ctrl, phrases):
        self.tables, self.t, self.ctrl, self.phrases = tables, t, ctrl, phrases
        self.mesh = tables.mesh
        self.cores = 4 * t
        # One row per DP group, [five U-wide ID vectors, five confidence vectors].
        self.packets = allocate(self.mesh, [4, 10 * (t // 6)], ttnn.uint32)
        # Only real positions take part in the lookup and DP reduce-scatter.
        # The TP projection still expects three four-row bands per wire page.
        def grid(count):
            return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, count // 12 - 1))])

        self.grid = grid(self.cores)
        self.pack_cores = 4 * residual_rows(t)
        self.pack_grid = grid(self.pack_cores)
        self.links = routed_num_links(self.mesh, axis=0)
        self.plan = collectives._plan(self.mesh, 1)
        # Four DP groups, six faces per token and four faces per 32x32 tile.
        self.part = allocate(self.mesh, [1, 1, 4 * t * 6 // 4 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.wire = allocate(self.mesh, [12, row_wire.shape(t)[1]], ttnn.float32)

    def lookup(self):
        kernels = []
        tabs = self.tables
        tensors = [self.ctrl, tabs.params, tabs.token_map]
        for layer, cfg in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
            io = [self.ctrl, tabs.params, tabs.token_map, *tabs.tables[layer], self.part, self.packets]
            kernels.append(_kernel("lookup.cpp", self.grid, self.cores, io, cfg, [layer, self.t // 6]))
            tensors.extend(tabs.tables[layer])
        cbs = [circular_buffer(self.grid, i, 1, 4096, ttnn.bfloat16) for i in range(2)]
        ttnn.generic_op(
            [*tensors, self.part, self.packets], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
        )

    def scatter(self):
        return ttnn.reduce_scatter(
            self.part, dim=2, cluster_axis=0, num_links=self.links, topology=ttnn.Topology.Linear
        )

    def pack(self, local):
        io = [local, self.wire]
        k = _kernel("pack.cpp", self.pack_grid, self.pack_cores, io, ttnn.ReaderConfigDescriptor(), [self.t])
        ttnn.generic_op(
            io,
            ttnn.ProgramDescriptor(
                kernels=[k], cbs=[circular_buffer(self.pack_grid, 0, 1, 2048, ttnn.bfloat16)], semaphores=[]
            ),
        )

    def gather(self):
        # Two 128-column pages per head, six pages per layer and column.
        self.plan.run(
            self.mesh, self.wire, self.phrases, pages=12, inner=6, page_bytes=2048 * (residual_rows(self.t) // 12), widen=False
        )

    def prepare(self):
        self.lookup()
        local = self.scatter()
        self.pack(local)
        self.gather()
