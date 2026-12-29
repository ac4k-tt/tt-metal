# SPDX-License-Identifier: Apache-2.0
"""Device-side Indexer stages. Buffers are allocated once for one static capacity."""

import ttnn

from ...config import verify_rows
from . import projection, scoring, selection
from .layout import extent
from .projection import cb, core_set, dm, kernel, math_config


def xy(md, p):
    n = md.worker_core_from_logical_core(ttnn.CoreCoord(*p))
    return (n.x, n.y)


def gate_program(md, worker, h, wg, gate, copies, consumers, gate_sources):
    window = 2
    cores = core_set([worker])
    x, y = worker
    wr = ttnn.RuntimeArgs()
    grid = md.compute_with_storage_grid_size()
    stripes = [("STRIPE_GATE", "2")]
    peers = []
    delay = 4294967295
    for i, (p, bank, lane, _) in enumerate(gate_sources):
        if i != 8 * lane + bank:
            raise ValueError("gate sources must be in lane-major, bank-minor order")
        a, b = xy(md, p)
        peers.append((a << 8) + b)
    defines = [("STREAM_QUERY", "1")]
    rectangle = [*xy(md, (0, 0)), *xy(md, (grid.x - 1, grid.y - 1)), grid.x * grid.y - 1]
    wr[x][y] = [*rectangle, *peers]
    rd = ttnn.RuntimeArgs()
    rd[x][y] = rectangle
    reader = [
        0,
        0,
        *ttnn.TensorAccessorArgs(h).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(gate).get_compile_time_args(),
    ]
    writer = [
        1,
        len(consumers),
        *ttnn.TensorAccessorArgs(wg).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(gate).get_compile_time_args(),
    ]
    kernels = [
        kernel(
            "gate_io.cpp",
            cores,
            dm(1, 1),
            reader,
            rd,
            [h.buffer_address(), 0, 0, delay, 0, window],
            [*defines, ("EARLY_H", "1")],
        ),
        kernel(
            "gate_io.cpp",
            cores,
            dm(0, 0),
            writer,
            wr,
            [wg.buffer_address(), 0, gate.buffer_address(), delay, copies.buffer_address(), window],
            [*defines, *stripes, ("NOTIFY_GATE_COPY", "1")],
        ),
        kernel(
            "gate_mm.cpp",
            cores,
            math_config(),
            [],
            ttnn.RuntimeArgs(),
            defines=[*stripes, *projection.product_defines(gate.shape[-2])],
        ),
    ]
    return (kernels, [cb(cores, i, n, 2048, ttnn.bfloat16) for i, n in ((0, 160), (1, 160), (16, 1))])


class Workspace:
    """Reuse one capacity-specific workspace for all eight selector calls."""

    def __init__(self, md, batch, max_width):
        from .key_routes import local_groups

        workers = 32
        extra_workers = 16 if batch <= 8 else 8
        self.md, self.u, self.t = md, batch // 4, verify_rows(batch)
        self.width = max_width
        self.grid = scoring.grid(md)
        self.heads = projection.placement(md, workers)
        available = [p for p in self.grid if p not in {worker for worker, *_ in self.heads}]
        if len(available) < self.t + 1 + workers:
            raise ValueError("not enough Tensix cores")
        self.gate_core = available.pop(0)
        self.expanded, self.reducers, self.rankers, self.free = local_groups(available, workers, extra_workers, self.t)
        self.scorers = self.expanded[:workers]
        self.block_reducers = self.reducers[: workers // 2]
        heads = [p for p, *_ in self.heads]
        self.pre_meta = selection.buffer(md, heads, 1, 16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.sorters = (self.pre_meta, [xy(md, p) for p in heads])

        def alloc(shape, dt=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory=ttnn.L1_MEMORY_CONFIG):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, layout, md, memory)

        self.q = alloc([self.u, 1, 192, 128])
        self.gate = alloc([1, 1, self.t, 32])
        self.copies = selection.buffer(md, self.grid, 32, 32, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        chunks = (max_width + 511) // 512
        pages = extent(self.t, max_width)
        link_bytes = self.t // 2 * 4096 + pages.groups * pages.mask_bytes
        # CB8 is allocated at the same address on all workers. Scorers,
        # selectors and Fabric link cores use it for disjoint purposes.
        self.score_pages = max(chunks, (link_bytes + 1023) // 1024)
        self.flags = selection.buffer(
            md, self.rankers, 1, (chunks + 3) // 4 * 16 + 32, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, zero=True
        )

    def projection_program(self, h, qr, swap, phase, wiq, wg, scorers):
        """Build the 32 logical WiQ streams and the Wg producer."""
        kernels, cbs = projection.descriptors(
            self.heads,
            qr,
            wiq,
            self.q,
            (swap, phase),
            xy(self.md, self.gate_core),
            self.pre_meta,
            wg,
            [xy(self.md, p) for p in scorers],
        )
        group = core_set([self.gate_core, *(p for p, *_ in self.heads)])
        cbs.insert(0, cb(group, 10, 160 // len(self.heads), 2048, ttnn.bfloat16))
        gate_kernels, gate_cbs = gate_program(
            self.md, self.gate_core, h, wg, self.gate, self.copies, scorers, self.heads
        )
        return (kernels + gate_kernels, cbs + gate_cbs)

    def local(self, h, qr, ctrl, swap, phase, wiq, wg, key, ratio, exchange, ids, *, build_pool=None, use_pool=None):
        if key.shape[-2] > self.width or ctrl.shape != ttnn.Shape([self.u, 8]):
            raise ValueError("input exceeds the static layout")
        for pool in (build_pool, use_pool):
            if pool is not None and (pool.ws is not self or ratio != 1):
                raise ValueError("candidate pool must share the r=1 workspace")
        scorers = self.scorers if build_pool is not None else self.expanded
        reducers = self.reducers if build_pool is None else self.block_reducers
        scored = scoring.descriptors(
            scorers,
            ctrl,
            self.q,
            self.gate,
            key,
            ratio,
            reducers,
            self.rankers,
            self.flags,
            self.copies,
            use_pool.mask if use_pool is not None else None,
        )
        kernels, cbs = self.projection_program(h, qr, swap, phase, wiq, wg, scorers)

        def extend(pair):
            extra_kernels, extra_cbs = pair
            kernels.extend(extra_kernels)
            cbs.extend(extra_cbs)

        extend(scored)
        extend(
            selection.descriptors(
                self.rankers, ctrl, self.flags, ids, key.shape[-2], ratio, exchange, build_pool, self.sorters
            )
        )
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, core_set(self.grid), 0) for i in range(10)]
        tensors = [h, qr, ctrl, swap, phase, wiq, wg, key, self.q, self.gate, self.copies, self.flags]
        tensors.append(self.pre_meta)
        if use_pool is not None:
            tensors.append(use_pool.mask)
        if build_pool is not None:
            block_kernels, block_cbs = build_pool.descriptors(ctrl)
            cbs = block_cbs + cbs
            kernels.extend(block_kernels)
            tensors.extend([build_pool.mask, build_pool.ready])
        tensors.append(ids)
        tensors.append(exchange.flags)
        cbs.insert(0, cb(core_set(self.grid), 8, self.score_pages, 1024, ttnn.bfloat16))
        return (tensors, exchange.program(kernels, cbs, sems, pool=build_pool, ctrl=ctrl))
