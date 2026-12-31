# SPDX-License-Identifier: Apache-2.0
"""One decode program for row gathering, the stock TT expert ring and routed output writes."""

import os
import struct

import ttnn

from ..buffers import circular_buffer
from .decode import _KERNELS, _accessors, _endpoints

_RING = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels"


def _grid(*rows):
    return ttnn.CoreRangeSet({ttnn.CoreRange(row[0], row[-1]) for row in rows})


def _expert_cores(mesh, workers):
    # The first eight logical columns straddle a NoC gap on Blackhole.
    # Use two vertical strips for the ring and its feeders. The return
    # shards and Fabric senders fit in contiguous horizontal strips.
    ring = [ttnn.CoreCoord(0, y) for y in range(8)]
    feed = [ttnn.CoreCoord(1, y) for y in range(8)]
    stage = [ttnn.CoreCoord(x, 2) for x in range(2, 6)]
    origins = []
    for cores, dx, dy in ((ring, 0, 1), (feed, 0, 1), (stage, 1, 0), (workers, 1, 0)):
        coords = [mesh.worker_core_from_logical_core(c) for c in cores]
        first = coords[0]
        if any((c.x, c.y) != (first.x + i * dx, first.y + i * dy) for i, c in enumerate(coords)):
            raise ValueError("the expert ring and staging cores must form contiguous NoC strips")
        origins.extend((first.x, first.y))
    return ring, feed, stage, origins


class _Workspace:
    def __init__(self, mesh, buffers, mapping, local_experts, links):
        self.endpoints = _endpoints(mesh, buffers, links)
        self.sparse, self.ids, _ = buffers.tt_dispatch_output_tensors
        self.output = buffers.tt_combine_output
        self.mapping = mapping
        self.local_experts = local_experts
        self.rows = int(self.output.shape[1])
        self.k = int(self.output.shape[0])
        experts = int(mapping.shape[-1])
        workers = self.endpoints.workers
        self.ring, self.feed, self.stage, coords = _expert_cores(mesh, workers)
        (drain,) = ttnn.corerange_to_cores(self.ids.memory_config().shard_spec.grid)
        drain = mesh.worker_core_from_logical_core(drain)
        self.ct = [
            self.rows,
            self.k,
            experts,
            local_experts,
            drain.x,
            drain.y,
            *coords,
            links,
            *_accessors(mapping, self.sparse, self.output),
        ]
        self.addresses = [t.buffer_address() for t in (self.sparse, self.ids, mapping, self.output)]
        self.all_cores = _grid(self.ring, self.feed, self.stage, workers)
        self.semaphores = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=self.all_cores, initial_value=0) for i in range(8)
        ]
        # CB0 (input) and CB1 (output) alias the two 32-row buffers required
        # by TT's ring. The first CB has the same address on all participants.
        shared = ttnn.CBDescriptor(
            64 * 10240, self.all_cores, [ttnn.CBFormatDescriptor(i, ttnn.bfloat16, 2048) for i in (0, 1)]
        )
        plan_bytes = 2 * experts + 4 * self.rows * (16 + self.k * 4) + 4 * local_experts
        self.cbs = [
            shared,
            circular_buffer(self.all_cores, 2, 1, (local_experts * 4 + 63) // 64 * 64, ttnn.uint32),
            circular_buffer(_grid(self.feed, workers), 8, 1, (plan_bytes + 63) // 64 * 64, ttnn.uint32),
            circular_buffer(_grid(self.feed), 9, 2, 20 * 2048, ttnn.uint32),
            circular_buffer(_grid(workers), 9, 1, 10240, ttnn.uint32),
        ]

    def run(self, producers, tensors):
        stage = ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / "stage.cpp"),
            core_ranges=_grid(self.stage),
            compile_time_args=self.ct,
            config=ttnn.ReaderConfigDescriptor(),
        )

        def build(rank):
            return [*producers(rank), stage]

        self.endpoints.run(
            "combine.cpp",
            [*tensors, self.sparse, self.ids, self.mapping, self.output],
            self.ct,
            self.addresses,
            self.cbs,
            build_local=build,
            semaphores=self.semaphores,
        )
        return self.output


def _ring_descriptors(ws, gate_up, down, layer, params):
    """Match the v0.28.2 packed expert format and the three unmodified ring kernel descriptors."""
    mesh = ws.endpoints.mesh
    n = len(ws.ring)
    nt = params["intermediate_size"] // 32
    banks = ttnn.corerange_to_cores(gate_up.memory_config().shard_spec.grid)
    if (
        len(banks) != n
        or banks != ttnn.corerange_to_cores(down.memory_config().shard_spec.grid)
        or any(c.y != 0 for c in banks)
        or down.dtype != gate_up.dtype
        or down.dtype not in (ttnn.bfloat4_b, ttnn.bfloat8_b)
        or params["has_bias"]
        or params["num_shared_experts_per_device"]
        or not 0 <= layer < int(down.shape[1])
        or params["intermediate_size"] % 32
    ):
        raise ValueError("expected matched BF4/BF8 weights for eight DRAM banks and a separate shared expert")
    bank_ids = [c.x for c in banks]
    physical = mesh.worker_core_from_logical_core
    core_grid = _grid(ws.ring)
    # H=160 tiles uses two 14-tile transactions per weight block and three slots.
    # The exchange width is the largest intermediate shard, at least two tiles.
    weight_size = 576 if down.dtype == ttnn.bfloat4_b else 1088
    ws.cbs.extend(
        [
            circular_buffer(core_grid, 3, 3 * 2 * 14, weight_size, down.dtype),
            circular_buffer(core_grid, 4, 1, 16, ttnn.float32),
            circular_buffer(core_grid, 5, 1, 16, ttnn.float32),
            circular_buffer(core_grid, 6, n * max(2, (nt + n - 1) // n), 2048, ttnn.bfloat16),
            circular_buffer(core_grid, 7, 2, 16, ttnn.uint32),
        ]
    )
    feed = physical(ws.feed[0])
    left, right = physical(ws.ring[0]), physical(ws.ring[-1])
    named = dict(
        num_experts=ws.local_experts,
        num_shared_experts=0,
        shared_expert_tp_factor=8,
        layer_id=layer,
        has_bias=0,
        num_cores=n,
        weight_cb_slots=3,
        mz_flags=0,
        ag_bb_x0=left.x,
        ag_bb_y0=left.y,
        ag_bb_x1=right.x,
        ag_bb_y1=right.y,
        ag_bb_dests=n - 1,
        num_banks=n,
        w2_pages_per_ring_core_total=int(down.buffer_num_pages()) // n,
        activation_function=int(params["activation_type"].value),
        activation_limit_bits=struct.unpack("<I", struct.pack("<f", params.get("activation_limit", 0.0)))[0],
        metadata_ready_semaphore_id=0,
        matmul_chunk_ready_semaphore_id=1,
        matmul_chunk_available_semaphore_id=2,
        per_expert_total_tokens_cb_id=2,
        tokens_per_chunk=32,
        tilize_drain_core_noc_x=feed.x,
        tilize_drain_core_noc_y=feed.y,
        combine_shard_width_tiles=160,
        tile_height=32,
        tile_width=32,
        tile_width_size_bytes=64,
        token_expert_row_offset=32,
        height_shard_dim=len(ws.stage),
        width_shard_dim=1,
        hidden_tiles=160,
        tiles_per_txn=14,
        intermediate_tiles=nt,
        noc_max_burst_bytes=16384,
        matmul_combine_sync_semaphore_id=3,
        compute_only=0,
        local_output=0,
        total_tokens=4 * ws.rows,
        e_t_entry_size=16,
        local_output_map_cb_id=9,
    )
    rt = ttnn.RuntimeArgs()
    # NoC1 follows decreasing y. Keep the original DRAM bank order.
    ordered = list(reversed(ws.ring))
    for i, c in enumerate(ordered):
        neighbor = physical(ordered[(i + 1) % n])
        rt[c.x][c.y] = [
            bank_ids[i],
            i % 4,
            gate_up.buffer_address(),
            down.buffer_address(),
            0,
            4,
            i,
            neighbor.x,
            neighbor.y,
            *bank_ids,
        ]
    shard_map = "{" + "".join(f"{physical(c).x}, {physical(c).y}, " for c in ws.stage) + "}"
    # dm0 and dm1 reserve an unused third tensor accessor when local_output=0.
    ct = _accessors(gate_up, down, ws.output)

    def kernel(file, config, defines=()):
        return ttnn.KernelDescriptor(
            kernel_source=f"{_RING}/{file}.cpp",
            core_ranges=core_grid,
            compile_time_args=ct,
            named_compile_time_args=list(named.items()),
            runtime_args=rt,
            defines=list(defines),
            config=config,
        )

    fidelity = os.getenv("MOE_COMPUTE_FIDELITY", "LoFi")
    if fidelity not in ("HiFi2", "HiFi3", "HiFi4"):
        fidelity = "LoFi"
    return [
        kernel(
            "dm0", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        ),
        kernel(
            "dm1",
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            [("OUTPUT_SHARD_CORE_MAP", shard_map)],
        ),
        kernel(
            "compute",
            ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                fp32_dest_acc_en=os.getenv("MOE_COMPUTE_FP32_ACC", "0") != "0",
                dst_full_sync_en=False,
                math_approx_mode=os.getenv("MOE_COMPUTE_APPROX", "1") != "0",
            ),
        ),
    ]


def compute(buffers, mapping, gate_up, down, layer, params, *, ep4, links):
    experts = int(mapping.shape[-1])
    ws = _Workspace(mapping.device(), buffers, mapping, experts // (4 if ep4 else 32), links)
    ring = _ring_descriptors(ws, gate_up, down, layer, params)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(ws.feed):
        rt[c.x][c.y] = [i]

    def producers(rank):
        feeder = ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / "feed.cpp"),
            core_ranges=_grid(ws.feed),
            compile_time_args=ws.ct,
            runtime_args=rt,
            common_runtime_args=[*ws.addresses, rank],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        )
        return [*ring, feeder]

    return ws.run(producers, [gate_up, down])
