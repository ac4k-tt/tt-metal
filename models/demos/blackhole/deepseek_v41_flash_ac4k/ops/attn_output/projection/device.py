# SPDX-License-Identifier: Apache-2.0
"""WoA and WoB projection kernels over the shared attention weights."""

from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import skinny

from ..collective import _grid

HERE = Path(__file__).resolve().parent


def paired_cores(mesh):
    """Keep NoC0 anchors. Use free NoC1 anchors before filling collisions."""
    grid = mesh.compute_with_storage_grid_size()

    def anchors(noc):
        pts = [(p.x, p.y) for p in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(mesh, noc)]
        if len(set(pts)) != 8 or len(pts) != 8:
            raise ValueError(f"expected 8 bank anchors, got {pts}")
        return pts

    first, second = (anchors(ttnn.NOC.NOC_0), anchors(ttnn.NOC.NOC_1))
    free = {(x, y) for y in range(grid.y) for x in range(grid.x)} - set(first) - set(second)
    for i, (x, y) in enumerate(second):
        if (x, y) in first:
            point = min(free, key=lambda p: (abs(x - p[0]) + abs(y - p[1]), abs(y - p[1]), p))
            second[i] = point
            free.remove(point)
    return [ttnn.CoreCoord(*p) for pair in zip(first, second) for p in pair]


def _kernel(path, cores, ct, args, common, config):
    return ttnn.KernelDescriptor(
        kernel_source=str(path),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=args,
        common_runtime_args=common,
        config=config,
    )


def _dm(proc, route):
    return ttnn.DataMovementConfigDescriptor(
        processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[proc],
        noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[route],
    )


class WoAB:
    """Use the same BFP8_B bank shards and FP32-accumulating custom_mm as SkinnyWoAB."""

    def __init__(self, mesh, wo_a, wo_b, capacity=12):
        if capacity not in (6, 12, 24):
            raise ValueError("expected 6, 12 or 24 rows")
        self.rows = capacity
        self.mt = max(2, (capacity + 7) // 8)
        self.cores = paired_cores(mesh)
        self.phys = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        self.ranges = _grid(self.cores)
        self.wa, self.wb = wo_a, wo_b

    def descriptor(self, c, part, targets, ctrl, *, hifi4=False):
        """Sixteen workers read both projections and notify the ten TP8 reducers."""
        mt = self.mt
        # For the one-slot Verify graph, prefetch both weight matrices
        # across the WoA exchange. The HiFi4 Draft path keeps its short ring.
        weight_batches = 18 if self.rows == 6 and not hifi4 else 4
        if c.dtype != ttnn.bfloat16 or c.layout != ttnn.ROW_MAJOR_LAYOUT or tuple(c.shape) != (5 * mt, 8192):
            raise ValueError("expected compact BF16 rotation input")
        if part.dtype != ttnn.bfloat16 or part.layout != ttnn.TILE_LAYOUT or tuple(part.shape) != (1, 1, 32, 5120):
            raise ValueError("expected tiled BF16 [1,1,32,5120]")
        if len(targets) != 10:
            raise ValueError("expected one TP8 reducer per 64-column block")
        wa, wb = (self.wa, self.wb)
        weight_args = [wa.buffer_address(), wb.buffer_address()]
        tensors = [c, wa, wb, part]
        kernels = []
        common = [c.buffer_address(), part.buffer_address()]
        for p in self.phys:
            common.extend([p.x, p.y])
        common.extend(x | y << 16 for x, y in targets)
        common.append(ctrl.buffer_address())
        # One reader per NoC at every DRAM bank. Separate kernel handles keep the routes static.
        for route in range(2):
            ids = range(route, 16, 2)
            region = _grid([self.cores[i] for i in ids])
            readers, writers = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
            for core in ids:
                p = self.cores[core]
                bank, lane = divmod(core, 2)
                readers[p.x][p.y] = [bank, lane]
                writers[p.x][p.y] = [core]
            kernels.append(
                _kernel(
                    HERE / "weights.cpp",
                    region,
                    [weight_batches],
                    readers,
                    weight_args,
                    _dm(1, route),
                )
            )
            # Semaphore 1 receives two rotation notifications per physical row.
            # Semaphore 2 signals completion of the producers for a TP8 block.
            ct = [mt, self.rows * 2]
            kernels.append(
                _kernel(
                    HERE / "exchange.cpp",
                    region,
                    ct + skinny._acc(c) + skinny._acc(part) + skinny._acc(ctrl),
                    writers,
                    common,
                    _dm(0, 1 - route),
                )
            )
        cbs = [
            skinny._tiny_cb(self.ranges, 0, 128 * mt),
            skinny._ring_cb(self.ranges, 1, weight_batches * 32),
            skinny._tiny_cb(self.ranges, 2, mt * 2),
            skinny._tiny_cb(self.ranges, 3, mt * 32),
            skinny._tiny_cb(self.ranges, 4, 10 * mt),
        ]
        cbs.append(
            ttnn.CBDescriptor(
                total_size=384,
                core_ranges=self.ranges,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=5, data_format=ttnn.uint32, page_size=384)],
            )
        )
        placement = ttnn.RuntimeArgs()
        kernels.append(
            _kernel(
                HERE / ("hifi.cpp" if hifi4 else "rows.cpp"),
                self.ranges,
                [mt],
                placement,
                [],
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    fp32_dest_acc_en=True,
                    math_approx_mode=not hifi4,
                    dst_full_sync_en=False,
                ),
            )
        )
        return kernels, cbs, tensors
