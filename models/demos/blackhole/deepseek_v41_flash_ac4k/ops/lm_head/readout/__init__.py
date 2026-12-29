# SPDX-License-Identifier: Apache-2.0
"""Readout and distribution of BF16 activation stripes to vocabulary projection cores."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
D = 5120
N = 32


def _rectangles(destinations):
    """Partition physical destinations exactly, including holes in the worker grid."""
    remaining = set(destinations)
    while remaining:
        x, y = min(remaining, key=lambda p: (p[1], p[0]))
        end_x, end_y = (x, y)
        while (end_x + 1, y) in remaining:
            end_x += 1
        while all((i, end_y + 1) in remaining for i in range(x, end_x + 1)):
            end_y += 1
        for i in range(x, end_x + 1):
            for j in range(y, end_y + 1):
                remaining.remove((i, j))
        yield (x, y, end_x, end_y)


class Readout:
    """Allocate the final RMS scale and standalone output before capture.

    Cores own consecutive 160-channel stripes in list order. Fused execution
    sends each stripe to the same shared CB offset on all projection workers.
    """

    def __init__(self, mesh, b_max, gamma, cores):
        import ttnn

        from ....config import residual_rows, verify_rows

        if tuple(gamma.shape) != (1, 1, 1, D) or len(cores) != N or (len(set(cores)) != N):
            raise ValueError("expected gamma[5120] and 32 distinct readout workers")
        self.tokens = verify_rows(b_max)
        self.t = residual_rows(self.tokens)
        self.distribution = Distribution(mesh, cores)
        self.gamma = gamma
        self.h = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.t, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def append(self, kernels, cbs, sems, x, pre, ctrl, consumers=None):
        import ttnn

        t = self.t
        packed = tuple(x.shape) == (1, 1, t, 4 * D)
        dense = tuple(x.shape) == (1, 1, 4 * t, D)
        if not (packed or dense) and tuple(x.shape) != (t, 1, 4, D):
            raise ValueError("expected X_next[T,1,4,D], [1,1,T,4D] or [1,1,4T,D]")
        if tuple(pre.shape) != (t, 1, 1, 4) or any(
            v.layout != ttnn.TILE_LAYOUT or v.dtype != ttnn.float32 for v in (x, pre)
        ):
            raise ValueError("expected tiled FP32 X_next and pre_F[T,1,1,4]")
        if (
            ctrl.layout != ttnn.ROW_MAJOR_LAYOUT
            or ctrl.dtype != ttnn.int32
            or len(ctrl.shape) != 2
            or (ctrl.shape[0] != self.tokens)
            or (ctrl.shape[1] < 32)
            or ctrl.shape[1] % 8
        ):
            raise ValueError("expected INT32 control[T,32] with slot descriptors in row 1")
        inputs = [x, pre, ctrl, self.gamma]
        self.distribution.append(kernels, cbs, sems, self.h, consumers, readout=inputs)
        return inputs + [self.h]


class Distribution:
    """The same multicast chain carries Verify readout stripes and the normalized Draft input."""

    h_cb = 3

    def __init__(self, mesh, cores):
        self.mesh = mesh
        self.cores = list(cores)

    def _physical(self, xy):
        import ttnn

        coord = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*xy))
        return (int(coord.x), int(coord.y))

    def append(self, kernels, cbs, sems, h, consumers, *, readout=None, draft_gamma=None):
        """Semaphore 0 paces senders, 1 coordinates RMS, 2..9 publish eight groups of four stripes."""
        import ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _bits, _merged_set

        consumers = list(consumers or ())
        workers = _merged_set(self.cores)
        union = _merged_set(self.cores + consumers)
        sems.extend(
            (
                ttnn.SemaphoreDescriptor(id=i, core_ranges=group, initial_value=0)
                for i, group in enumerate((union, workers))
            )
        )
        sems.extend(ttnn.SemaphoreDescriptor(id=i + 2, core_ranges=union, initial_value=0) for i in range(8))
        cbs.append(_cb(union, self.h_cb, 160, 2048, ttnn.bfloat16))
        cbs.append(_cb(union, 14, 1, 32, ttnn.int32))
        destinations = [self._physical(p) for p in consumers]
        rects = list(_rectangles(destinations))
        senders = [self._physical(p) for p in self.cores]
        ranks = ttnn.RuntimeArgs()
        for rank, (cx, cy) in enumerate(self.cores):
            px, py = senders[rank]
            own_rect = next(
                (i for i, (x0, y0, x1, y1) in enumerate(rects) if x0 <= px <= x1 and y0 <= py <= y1), len(rects)
            )
            sx, sy = senders[(rank + 1) % N]
            ranks[cx][cy] = [rank, own_rect, sx | sy << 8]

        def add(name, args, config, common=()):
            defines = [("LM_H", str(self.h_cb)), ("LM_STRIPE", "11"), ("LM_GATE", "14")]
            if name == "writer":
                defines.extend([("LM_H_GROUPS", "8"), ("LM_CHAIN", "1"), ("LM_CHAIN_WIDTH", str(N))])
                if draft_gamma is not None:
                    defines.append(("LM_DRAFT_RMS", "1"))
                elif readout is None:
                    defines.append(("LM_NORMALIZED_INPUT", "1"))
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(ROOT / f"{name}.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=workers,
                    defines=defines,
                    compile_time_args=args,
                    runtime_args=ranks if name != "compute" else ttnn.RuntimeArgs(),
                    common_runtime_args=list(common),
                    config=config,
                )
            )

        if readout is not None:
            x, _pre, ctrl, _gamma = readout
            t = int(h.shape[2])
            blocks = (t + 7) // 8
            pages = [
                (0, blocks),
                (1, 5 * blocks),
                (2, 1),
                (4, 5),
                (5, 1),
                (6, 1),
                (7, 5),
                (8, 1),
                (9, 5),
                (12, 1),
                (13, 1),
            ]
            cbs.extend(_cb(workers, i, size, 4096, ttnn.float32) for i, size in pages)
            cbs.extend(_cb(workers, i, 5, 2048, ttnn.bfloat16) for i in (11, 10))
            peers = [a for p in senders for a in p]
            packed = tuple(x.shape) == (1, 1, t, 4 * D)
            add(
                "reader",
                [t, int(ctrl.shape[1]) * 4, int(packed)] + [a for v in readout for a in _acc(v)],
                ttnn.ReaderConfigDescriptor(),
                [v.buffer_address() for v in readout] + peers,
            )
            add(
                "compute",
                [t, _bits(1e-20)],
                ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
            )
        elif draft_gamma is not None:
            self._norm(kernels, cbs, sems, workers, senders, h, draft_gamma)
        routes = [x0 | y0 << 8 | x1 << 16 | y1 << 24 for x0, y0, x1, y1 in rects]
        routes += [px | py << 8 for px, py in destinations]
        add(
            "writer",
            [len(destinations), len(rects)] + _acc(h),
            ttnn.WriterConfigDescriptor(),
            [h.buffer_address()] + routes,
        )

    def _norm(self, kernels, cbs, sems, workers, senders, hidden, gamma):
        """Square five tiles per sender. Keep the release kernel's single 160-tile reduction in column order."""
        import ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _bits

        # The RMS kernel uses semaphores 0 and 1. Publication to the
        # vocabulary workers uses 2..9, with its own sender chain on 10.
        sems.append(ttnn.SemaphoreDescriptor(id=10, core_ranges=workers, initial_value=0))
        # CB3 is shared with the projection. CB10 is the normalized stripe.
        ids = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]
        for index, count in zip(ids, (5, 5, 1, 1, 5, 160, 1, 1, 5, 5), strict=True):
            cbs.append(_cb(workers, index, count, 2048, ttnn.bfloat16))

        rd, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        x0, y0 = senders[0]
        for i, (x, y) in enumerate(self.cores):
            if senders[i] != (x0 + i % 4, y0 + i // 4):
                raise ValueError("Draft RMS requires a contiguous 4 by 8 readout rectangle")
            rd[x][y] = [int(i == 0), 0, N, i, 5 * i, 5, _bits(1e-20)]
            cp[x][y] = [5, _bits(1.0 / D), int(i == 0), 160]
        root = Path(draft_fused.AKDIR)
        kernels.extend(
            [
                ttnn.KernelDescriptor(
                    kernel_source=str(root / "qkn_reader.cpp"),
                    core_ranges=workers,
                    compile_time_args=[0, 1, 2, 4, 5, 6, 8, x0, y0, 4, *_acc(hidden), *_acc(gamma)],
                    runtime_args=rd,
                    common_runtime_args=[hidden.buffer_address(), gamma.buffer_address()],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(root / "qkn_compute.cpp"),
                    core_ranges=workers,
                    compile_time_args=ids,
                    runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=True
                    ),
                ),
            ]
        )
