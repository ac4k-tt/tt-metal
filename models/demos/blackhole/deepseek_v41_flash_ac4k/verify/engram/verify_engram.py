# SPDX-License-Identifier: Apache-2.0
"""Bind the two model Engram layers. All activation handoffs use local CBs."""

from pathlib import Path

import ttnn

from ...config import residual_rows, verify_rows
from . import stream_buffers, transport
from .row_wire import shape
from .stream_buffers import DEPTH

HERE = Path(__file__).resolve().parent
F32 = ttnn.float32


def _cb(grid, idx, n, page=4096, fmt=F32, **kw):
    spec = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page, **kw)
    return ttnn.CBDescriptor(total_size=n * page, core_ranges=grid, format_descriptors=[spec])


def _acc(*tensors):
    return [a for v in tensors for a in ttnn.TensorAccessorArgs(v).get_compile_time_args()]


def _kernel(name, grid, config, ct):
    return ttnn.KernelDescriptor(
        kernel_source=str(HERE / (name + ".cpp")),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        config=config,
        compile_time_args=ct,
        runtime_args=ttnn.RuntimeArgs(),
    )


def _compute(name, grid, t, fp32):
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in fp32:
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    return _kernel(name, grid, config, [t])


def _check(tensor, shape, dtype, layout=ttnn.TILE_LAYOUT):
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor.layout != layout:
        raise ValueError(f"expected {shape} {dtype} {layout}, got {tensor.shape} {tensor.dtype} {tensor.layout}")


def gate_order():
    """Index the same 80 workers by (stream pair, lane), without changing the lane's column."""
    return tuple(8 * ((i % 40) // 4) + 4 * (i // 40) + i % 4 for i in range(80))


def phrase_workers():
    """Return the gate worker owning each E role, including the control senders.

    Roles 0..47 produce E in logical column order. Leave the two relay
    positions on workers 48 and 52: only their stream pair has a free
    semaphore 5. Keep the X, K, V and output owners completely unchanged.
    """
    order = gate_order()
    reserved = (48, 52)
    by_row = {}
    for y in range(10):
        for side in range(2):
            points = (8 * y + 4 * side + (x + y) % 4 for x in range(4))
            by_row[y, side] = [order.index(p) for p in points if order.index(p) not in reserved][:3]
    workers = []
    for i in range(24):
        for lane in range(2):
            y = 1 + 3 * i % 8
            side = (lane + i) % 2
            workers.append(by_row[y, side][i // 8])
    free = iter(sorted(set(range(80)) - set(workers) - set(reserved)))
    workers.extend(r if r in reserved else next(free) for r in range(48, 80))
    if sorted(workers) != list(range(80)):
        raise ValueError("duplicate phrase role")
    return tuple(workers)


def root_side(index):
    """Select the DM descriptor. Both gate data and readiness use its NoC."""
    return (index ^ index // 4) % 2


def worker_ids(workers):
    ids = [255] * 120
    for index, (x, y) in enumerate(workers):
        ids[12 * y + x] = index
    return ids


def placement(mesh):
    grid = mesh.compute_with_storage_grid_size()
    anchors = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(mesh, 0)
    if len(anchors) != 8 or grid.x < 12 or grid.y < 10:
        raise ValueError("need 8 GDDR banks and a 12x10 grid")
    free = [(x, y) for y in range(2, 8) for x in (0, 1, 6, 7)]
    banks = [[] for _ in anchors]
    for _ in range(3):
        for bank, a in zip(banks, anchors, strict=True):
            p = min(free, key=lambda p: (abs(p[0] - a.x) + abs(p[1] - a.y), abs(p[1] - a.y)))
            free.remove(p)
            bank.append(p)
    points = sum(banks, [])
    points += [(x, y) for y in range(10) for x in (2, 3, 4, 5, 8, 9, 10, 11)]
    points += [(x, y) for y in range(2) for x in (0, 1)]
    points += [(x, y) for y in range(2) for x in (6, 7)] + [(0, 8), (1, 8)]
    return [ttnn.CoreCoord(*p) for p in points]


def rectangles(cores):
    remaining = {(c.x, c.y) for c in cores}
    result = []
    while remaining:
        x, y = min(remaining)
        right, bottom = (x, y)
        while (right + 1, y) in remaining:
            right += 1
        while all((i, bottom + 1) in remaining for i in range(x, right + 1)):
            bottom += 1
        for i in range(x, right + 1):
            for j in range(y, bottom + 1):
                remaining.remove((i, j))
        result.append((x, y, right, bottom))
    return result


def ranges(cores):
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(right, bottom))
            for x, y, right, bottom in rectangles(cores)
        ]
    )


def _switches(*names):
    return [("ENGRAM_" + key, "1") for key in names]


def _values(name, values):
    return ("ENGRAM_" + name, ",".join(map(str, values)))


class VerifyEngram:
    """One dispatch sharing the graph's control rows, phrase inputs and TP8 credits."""

    def __init__(self, mesh, b_max, layer, rows, ctrl, wkv, w, *, previous=None):
        if layer not in (1, 14):
            raise ValueError("Verify Engram requires layer 1 or 14")
        tokens = verify_rows(b_max)
        self.mesh, self.t, self.layer = mesh, residual_rows(tokens), layer
        _check(rows, shape(self.t), F32, ttnn.ROW_MAJOR_LAYOUT)
        _check(ctrl, (tokens, 32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        _check(wkv, (1, 1, 6144, 3200), ttnn.bfloat8_b)
        _check(w, (1, 1, 4, 5120), F32)
        if any(v.device() != mesh or v.memory_config() != ttnn.DRAM_MEMORY_CONFIG for v in (wkv, rows, ctrl)):
            raise ValueError("expected graph-owned interleaved DRAM Engram projection, phrase and control tensors")
        if previous is not None and (
            layer != 14
            or previous.layer != 1
            or previous.mesh != mesh
            or previous.t != self.t
            or previous.rows is not rows
            or previous.ctrl is not ctrl
        ):
            raise ValueError("share credits only across layers 1 and 14 of the same graph")
        self.rows, self.ctrl, self.wkv, self.w = rows, ctrl, wkv, w
        # The residual is consumed in its own attention sublayer before the next Engram.
        self.y = (
            previous.y
            if previous is not None
            else ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.t, 20480]), F32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
        )
        cores = placement(mesh)
        # The 24 readers serve three stripes per DRAM bank in reverse bank order.
        self.workers = [cores[3 * (7 - i // 3) + i % 3] for i in range(24)] + [ttnn.CoreCoord(1, 9)]
        self.gates = [cores[24 + i] for i in gate_order()]
        self.roots, self.ports = cores[104:108], cores[108:]
        if self.t == 24:
            self.roots += [ttnn.CoreCoord(x, y) for y in (8, 9) for x in (6, 7)]
        self.network = ranges(self.ports + self.gates)
        self.credit = (
            ttnn.create_global_semaphore(mesh, ranges(self.ports), 0, ttnn.BufferType.L1_SMALL)
            if previous is None
            else previous.credit
        )

    def packed(self, cores):
        physical = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        return [p.x + 256 * p.y for p in physical]

    def __call__(self, x, pre):
        if x.device() != self.mesh or pre.device() != self.mesh or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError("expected graph-bound X in DRAM and pre_F on the same mesh")
        _check(x, (1, 1, self.t, 20480), F32)
        _check(pre, (self.t, 1, 1, 4), F32)
        rows, ctrl = self.rows, self.ctrl
        four_slots = self.t == 24

        proj, gates, roots = map(ranges, (self.workers, self.gates, self.roots))
        grid = ranges(self.workers + self.gates + self.roots + self.ports)
        net = ranges(self.gates + self.roots + self.ports)
        height = 16 if self.t == 12 else 32
        groups = dict(grid=grid, net=net, proj=proj, gates=gates, roots=roots, ports=ranges(self.ports))

        groups["proj2"] = ranges(self.workers[:24])
        groups["proj4"] = ranges(self.workers[24:])
        cbs = []
        for cb in stream_buffers.plan(self.t):
            short = not four_slots and cb.index in stream_buffers.SHORT_ALIASES

            tile = dict(tile=ttnn.TileDescriptor(height, 32)) if cb.index == 0 or short else {}
            if four_slots and cb.index in stream_buffers.SHORT_ALIASES:
                formats = [
                    ttnn.CBFormatDescriptor(
                        buffer_index=i, data_format=ttnn.bfloat16, page_size=h * 64, tile=ttnn.TileDescriptor(h, 32)
                    )
                    for i, h in ((cb.index, 32), (stream_buffers.SHORT_ALIASES[cb.index], 16))
                ]
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=cb.pages * cb.page_size, core_ranges=groups[cb.group], format_descriptors=formats
                    )
                )
                continue
            cbs.append(_cb(groups[cb.group], cb.index, cb.pages, cb.page_size, getattr(ttnn, cb.dtype), **tile))

        # Semaphore 4 is free on projection workers. Four-slot gates use one
        # additional token to switch tile size for K=3.
        guard = [("ENGRAM_CTRLW", "4")]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(8)]
        if four_slots:
            sems.append(ttnn.SemaphoreDescriptor(id=8, core_ranges=gates, initial_value=0))

        coords = self.packed(self.gates)
        gate_inputs = [x, self.w, self.y, ctrl]
        dm = _kernel("gate_reader", gates, ttnn.ReaderConfigDescriptor(), [self.t, *_acc(*gate_inputs, rows)])
        dm.common_runtime_args = [
            *(v.buffer_address() for v in gate_inputs),
            *self.packed(self.roots[:4]),
            rows.buffer_address(),
            int(self.layer == 14),
        ]

        flags = _switches("STREAM", "PIPELINED_GATE", "SPLIT_GATE")
        e_sources = []
        if four_slots:
            workers = phrase_workers()
            flags.append(_values("E_ROLES", (workers.index(w) for w in range(80))))
            e_sources = [_values("E_XY", (coords[w] for w in workers[:48]))]
        flags += _switches("FIT16" if four_slots else "TILE16", "TALLGATE")
        if four_slots:
            flags.append(("ENGRAM_K3TILE", "8"))
        flags.append(("ENGRAM_STAT_BANDS", "3"))
        if four_slots:
            flags += _switches("TWIN")
        aligned = _switches("PAGE25", "HALVES25")
        boxes = rectangles([self.mesh.worker_core_from_logical_core(c) for c in self.workers])
        dm.defines = (
            flags
            + aligned
            + [_values("PROJ_XY", self.packed(self.workers))]
            + _switches("PACKET", "DUAL")
            + (_switches("TRIM") if four_slots else [])
            + _switches(
                "EARLY", "WPAGE", "WIRE", "PREFETCH", "DENSE", "FOLDKV", "SLIM", "LIVE", "QUIET", "IDLE", "SKIPPROJ"
            )
            + guard
            + _switches("GATEARGS")
            + [
                _values("PEERS", coords[:40]),
                _values("TREE_BOXES", (v for box in boxes for v in box)),
                ("ENGRAM_E_ROOT", str(coords[48])),
            ]
            + _switches("HANDOFF")
        )
        if four_slots:
            dm.defines = dm.defines + [_values("EXTRA_ROOTS", self.packed(self.roots[4:]))]
        gate = _compute("gate_compute", gates, self.t, (1, 2, 4, 18, 20, 19))
        gate.defines = (
            flags
            + _switches("REGS", "WPAGE", "WIRE", "PADGATE", "VQUAD")
            + (_switches("K3FAST") if four_slots else [])
            + _switches("PREX", "KCOMPACT", "KQUAD", "FOLDKV", "GATEARGS")
        )
        common = [dm, gate]
        directions = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
        for side, config in enumerate(directions):
            selected = [c for i, c in enumerate(self.roots) if root_side(i) == side]
            reduction = _kernel("reduce_reader", ranges(selected), config, [])
            reduction.defines = (
                flags + _switches("MCAST", "LINKGATE", "PADGATE", "ONECAST") + [_values("GATE_XY", coords)]
            )
            common.append(reduction)
        reduce_compute = _compute("reduce_compute", roots, 12, (9,))
        reduce_compute.defines = flags
        common.append(reduce_compute)
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, dst_full_sync_en=True
        )
        math = _kernel("stream_compute", proj, compute, [self.t, DEPTH])
        ids = worker_ids((c.x, c.y) for c in self.workers)
        weight_flags = (
            _switches("TIGHT")
            + aligned
            + _switches("QUIET", "SKIPPROJ")
            + (_switches("K3TILE", "FIT16") if four_slots else _switches("TILE16"))
            + _switches("CASCADE")
            + [_values("WORKER_IDS", ids)]
        )
        math.defines = weight_flags
        common.append(math)
        if four_slots:
            weight_flags = weight_flags + [("ENGRAM_WWINDOW", "3")]
        reader_flags = (
            weight_flags
            + _switches("FLIP")
            + guard
            + _switches("HANDOFF", "DENSE", "FOLDKV", "NEXTWE", "SLIM", "LIVE", "SEVENW", "REMOTEINBOX", "EARLYCB")
            + e_sources
            + [_values("GATE_XY", coords)]
            + _switches("IDLE")
        )
        program = ttnn.MeshProgramDescriptor()
        bindings = transport.descriptors(
            self.wkv, self.ports + self.gates, self.network, self.credit, self.y, ctrl, self.t
        )
        for flat, (coord, sender, finish) in enumerate(bindings):
            kernels = [sender, *common]
            for path, config in enumerate(directions):
                kernel = _kernel("stream_reader", proj, config, [self.t, path, DEPTH])
                kernel.common_runtime_args = [self.wkv.buffer_address(), flat % 8]
                kernel.defines = reader_flags
                kernels.append(kernel)
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
            finish(desc)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        ttnn.generic_op([x, self.w, self.wkv, rows, ctrl, self.y], program)
        return self.y, pre
