# SPDX-License-Identifier: Apache-2.0
"""Verify 03, a static Blackhole program for layers 1 through 39."""

import struct
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import ttnn

from ...config import residual_rows, verify_rows
from ..mhc import register_constants

D, WIDTH = 5120, 1792
C0 = [(x, y) for y in range(4) for x in range(2, 6)]
C1 = [(x, y) for y in range(3) for x in range(8, 12)] + [(7, y) for y in range(6, 10)]
READOUT = [pt for i in range(16) for pt in (C1[i], C0[i])]
POST = [(x, 8) for x in range(6)]
RELAY = [(7, 0), (0, 2)]
LEFT = [(x, y) for y in range(4, 8) for x in range(7)]
RIGHT = [(x, y) for y in range(3, 10) for x in range(8, 12)]
QKV = RIGHT + LEFT
SHARED_FLAGS = (
    ("AF_LOCAL", "0"),
    ("AF_POST_GROUPS", "1"),
    ("AF_COMPRESSION", "0"),
    ("AF_DIRECT_H", "0"),
    ("AF_STREAM_FIRST", "0"),
    ("AF_PREFETCH_X", "0"),
    ("AF_HOLD_QKV", "0"),
    ("AF_BALANCE_H", "0"),
    ("AF_H_BATCH", "4"),
    ("AF_DEFER_H", "0"),
    ("AF_TAIL_PACKET", "1"),
    ("AF_TAIL_FIRST", "5"),
    ("AF_FIXED_SETUP", "0"),
    ("AF_EARLY_INIT", "0"),
    ("AF_SPLIT_GATES", "0"),
    ("AF_QUEUE_H", "1"),
    ("AF_MULTICAST_GATHER", "0"),
    ("AF_DIRECT_TAIL", "0"),
    ("AF_PUBLISH_H", "0"),
    ("AF_SPLIT_GATHER", "0"),
    ("AF_SPLIT_PREFIX", "0"),
    ("AF_GATHER_BITMAP", "0"),
    ("AF_TAIL_H", "0"),
    ("AF_LEFT_H", "0"),
    ("AF_SKIP_IDLE", "0"),
    ("AF_FIRST_ACK", "0"),
    ("AF_STAGE_WA", "0"),
    ("AF_DEDICATED_WA", "0"),
)

KDIR = Path(__file__).resolve().with_name("kernels")
FP, BF = (ttnn.float32, ttnn.bfloat16)
DRAM, L1 = (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _acc(tensor):
    return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def _cb(cores, index, pages, page_size, dtype):
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
    return ttnn.CBDescriptor(total_size=pages * page_size, core_ranges=cores, format_descriptors=[fmt])


def _merged_set(cores):
    """Coalesce equal horizontal runs on adjacent rows, including disjoint NoC groups."""
    rectangles = []
    previous = {}
    rows = sorted({(y, x) for x, y in cores})
    for y, points in groupby(rows, key=lambda p: p[0]):
        current = {}
        for _, run in groupby(enumerate(points), key=lambda item: item[1][1] - item[0]):
            columns = [point[1] for _, point in run]
            span = (columns[0], columns[-1])
            idx = previous.get(span)
            if idx is None or rectangles[idx][3] != y - 1:
                idx = len(rectangles)
                rectangles.append([columns[0], y, columns[-1], y])
            else:
                rectangles[idx][3] = y
            current[span] = idx
        previous = current
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x1, y1)) for x, y, x1, y1 in rectangles]
    )


def half_tile(idx):
    return ttnn.CBFormatDescriptor(buffer_index=idx, data_format=BF, page_size=1024, tile=ttnn.TileDescriptor(16, 32))


def tile_view(cb, idx, rows):
    if rows == 12:
        cb.format_descriptors = [*cb.format_descriptors, half_tile(idx)]
    return cb


def projection_input_view(blocks, ws):
    tile_view(blocks, 26, ws.rows)
    return blocks


def projection_outputs(cores, ws):
    result = tile_view(ttnn.cb_descriptor_from_sharded_tensor(10, ws.qa_k0), 27, ws.rows)
    return [result]


class Output(NamedTuple):
    x: object
    pre: object
    post: object
    comb: object
    h: object | None
    qa_k0: object
    tap: object | None


class Workspace:
    """One instance per service capacity. Consume all transient outputs before reuse."""

    def __init__(self, mesh, b_max, *, taps=(37, 38, 39)):
        self.mesh = mesh
        self.tokens = verify_rows(b_max)
        r = self.rows = residual_rows(self.tokens)
        grid = mesh.compute_with_storage_grid_size()
        if grid.x < 12 or grid.y < 10:
            raise ValueError("AttnFront requires a 12 x 10 Blackhole worker grid")

        def allocate(shape, dtype=FP, memory=DRAM):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, mesh, memory)

        self.pre = allocate([r, 1, 1, 4])
        self.post = allocate([r, 1, 4, 1])
        self.comb = allocate([r, 1, 4, 4])
        self.h = allocate([1, 1, self.tokens, D], BF, L1)
        spec = ttnn.ShardSpec(_merged_set(QKV), [32, 32], ttnn.ShardOrientation.ROW_MAJOR)
        out = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)
        self.qa_k0 = allocate([1, 1, self.tokens, WIDTH], BF, out)
        self.taps = {i: allocate([1, 1, self.tokens, D], memory=DRAM) for i in taps}


class AttnFront:
    """Bind layer weights once. K and slot occupancy are device-side inputs."""

    def __init__(self, workspace, layer, gamma, fn, base, scale, wqkv):
        if layer is not None and layer not in range(1, 40):
            raise ValueError("L0 belongs to VerifyL0; expected layer 1..39")
        self.ws, self.layer = workspace, layer
        self.w, self.gamma = fn, gamma
        constants = register_constants(base, scale, compact=True)
        self.constants = ttnn.from_torch(
            constants,
            dtype=FP,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(workspace.mesh),
            device=workspace.mesh,
            memory_config=L1,
        )
        self.qkv = wqkv

    def __call__(self, x, pre_f, ctrl, *, publish_h=True):
        ws, r = (self.ws, self.ws.rows)
        x_shape = (1, 1, r, 4 * D)
        if tuple(x.shape) != x_shape or x.dtype != FP or x.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"expected FP32 TILE streams {x_shape}")
        if tuple(pre_f.shape) != (r, 1, 1, 4) or pre_f.dtype != FP or pre_f.layout != ttnn.TILE_LAYOUT:
            raise ValueError("expected FP32 TILE previous pre_F [R,1,1,4]")
        if tuple(ctrl.shape) != (ws.tokens, 32) or ctrl.dtype != ttnn.int32 or ctrl.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("expected VerifyL0 INT32 ROW_MAJOR control [R,32]")
        if pre_f.memory_config() not in (DRAM, L1) or x.memory_config() not in (DRAM, L1):
            raise ValueError("expected interleaved DRAM or L1")
        if ctrl.memory_config() != DRAM:
            raise ValueError("control must be bank-interleaved DRAM")
        tap = ws.taps.get(self.layer)
        out = Output(x, ws.pre, ws.post, ws.comb, ws.h, ws.qa_k0, tap)
        stages = POST[: r // 4]
        relays = RELAY
        c, s, q, h = map(_merged_set, (READOUT, stages, QKV, relays))
        grid_points = [(x, y) for y in range(10) for x in range(12)]
        all_cores = _merged_set(grid_points)
        tap_buffer = tap
        cbs, kernels = ([], [])
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(11)]

        def xy(core):
            v = ws.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))
            return [int(v.x), int(v.y)]

        def buffers(cores, sizes, dtype=FP):
            for idx, count in sizes:
                cbs.append(_cb(cores, idx, count, 4096 if dtype == FP else 2048, dtype))

        receivers = QKV + relays
        shared = _merged_set(READOUT + receivers)
        cbs.append(projection_input_view(_cb(shared, 22, 160, 2048, BF), ws))
        buffers(_merged_set(READOUT + relays[:1]), [(28, 1), (13, 1)])
        xx = _cb(c, 20, 20, 4096, FP)
        if tap_buffer is not None:
            xx.format_descriptors = [
                *xx.format_descriptors,
                ttnn.CBFormatDescriptor(buffer_index=21, data_format=FP, page_size=4096),
            ]
        cbs.append(xx)
        buffers(_merged_set(READOUT + stages), [(1, 4)])
        buffers(c, [(0, 4), (2, 1), (12, 1), (15, 1)])
        buffers(c, [(4, 5)])
        buffers(c, [(5, 1)])
        buffers(c, [(6, 1)])
        buffers(c, [(7, 5)])
        buffers(c, [(8, 1)])
        buffers(c, [(23, 5)], BF)
        buffers(c, [(10, 5)], BF)
        extra = ()
        if tap_buffer is not None:
            buffers(c, [(19, 5)])
            extra = (tap_buffer,)
        links = xy(relays[0]) + xy(relays[1])
        first = xy(C0[0]) + xy(C1[0])[:1]
        buffers(h, [(12, 1)])
        buffers(c, [(24, 15)])
        buffers(c, [(11, 20), (14, 20), (17, 1)])
        buffers(s, [(0, 5), (2, 1), (5, 1), (7, 12), (18, 1)])
        buffers(s, [(3, 1)])
        cbs.append(_cb(q, 16, 160, 1088, ttnn.bfloat8_b))
        cbs.extend(projection_outputs(q, ws))
        buffers(q, [(18, 1)])
        bounds = [xy(LEFT[0]), xy(RIGHT[0])]
        data = tuple(i // 2 % 4 * 8 + 4 * (i % 2) + (2, 3, 1, 0)[i // 8] for i in range(32))
        dest = [v for point in stages for v in xy(point)]
        readers, writers, compute = (ttnn.RuntimeArgs() for _ in range(3))
        # Both data movers and compute use identical core roles. Pad to fixed
        # runtime-argument offsets before publishing the reader/writer roles.
        for y0 in range(10):
            for x0 in range(12):
                pt = (x0, y0)
                a, b = ([], [])
                cr = rr = wr = 5
                if pt in QKV:
                    cr = rr = wr = 0
                    a = b = [QKV.index(pt), 0]
                elif pt in READOUT:
                    cr = rr = wr = 1
                    i = READOUT.index(pt)
                    a = [data[i], i]
                    a += links
                    stripe, bank = divmod(data[i], 8)
                    b = [data[i], stripe * 160 + bank, (stripe + bank) % 4]
                    b += links[2:]
                    b += dest
                elif pt in stages:
                    cr = rr = wr = 2
                    a = b = [4 * stages.index(pt)]
                elif pt in relays:
                    i = relays.index(pt)
                    rr, wr = (3 + i, 3)
                    b = [i, *bounds[i]]
                readers[x0][y0] = a + [0] * (6 - len(a)) + [rr]
                writers[x0][y0] = b + [0] * (17 - len(b)) + [wr]
                compute[x0][y0] = [cr]

        def add(role, rt, cfg, slot, sections):
            ct, ca = [], []
            flags = [("AF_ROLE", str(slot)), ("AF_ROWS", str(r)), *SHARED_FLAGS]
            if role == "reader":
                flags.append(("AF_STORE_H", str(int(publish_h))))
            for tag, args, shared in sections:
                flags.extend([(f"AF_{tag}_CT", str(len(ct))), (f"AF_{tag}_ARGS", str(len(ca)))])
                ct.extend(args)
                for v in shared:
                    ct.extend(_acc(v))
                    ca.append(v.buffer_address())
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KDIR / f"front_{role}.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=all_cores,
                    compile_time_args=ct,
                    runtime_args=rt,
                    common_runtime_args=ca,
                    config=cfg,
                    defines=flags,
                )
            )

        add(
            "reader",
            readers,
            ttnn.ReaderConfigDescriptor(),
            6,
            [
                ("Q", [r, 0], (self.qkv,)),
                ("C", [r, *first, int(bool(extra))], (self.gamma, tap_buffer if extra else self.gamma, ws.h, x)),
                ("S", [128, r, 0], (self.constants, ctrl)),
                ("G", [r, *first], (pre_f,)),
            ],
        )
        add(
            "writer",
            writers,
            ttnn.WriterConfigDescriptor(),
            17,
            [
                ("Q", [], (ws.qa_k0,)),
                ("C", [r, int(x.memory_config() == DRAM)], (x, ctrl, ws.h, self.w)),
                ("S", [], (ws.pre, ws.post, ws.comb)),
                ("A", [r, *first, *bounds[0], *bounds[1], *xy(stages[0]), len(stages)], (ctrl,)),
            ],
        )
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        if tap_buffer is not None:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[21] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
        add(
            "compute",
            compute,
            cfg,
            0,
            [("C", [r, _bits(D * 1e-20), int(bool(extra))], ()), ("S", [20, _bits(1e-06), _bits(2.048e-16)], ())],
        )
        tensors = [
            x,
            pre_f,
            ctrl,
            self.gamma,
            self.w,
            self.constants,
            self.qkv,
            *out[1:-1],
            *extra,
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        ttnn.generic_op(tensors, prog)
        return out if publish_h else out._replace(h=None)
