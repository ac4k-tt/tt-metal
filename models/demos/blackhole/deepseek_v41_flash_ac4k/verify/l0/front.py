# SPDX-License-Identifier: Apache-2.0
"""Single-program L0. The schedule depends only on the service capacity."""

from enum import IntEnum


class Role(IntEnum):
    # Same order as kernels/front.h.
    QKV = 0
    MIX = 1
    NORM = 2
    RMS = 3
    POST = 4
    RELAY = 5
    ROPE = 6
    IDLE = 7


GRID = [(x, y) for y in range(10) for x in range(12)]
WEIGHT_PAGES = 100
ROOT = (7, 1)
RELAYS = [(7, 7), (0, 2)]
Q_LEFT = tuple((x, y) for y in range(4, 8) for x in range(7))
Q_RIGHT = tuple((x, y) for y in range(3, 10) for x in range(8, 12))


# CoreRangeSet enumerates the right rectangle first. Its worker index
# is the column of the common interleaved QKV weight and of the L1 result.
SHARD_ORDER = Q_RIGHT + Q_LEFT


def groups(rows, rope_workers):
    if rows not in (6, 12, 24) or rope_workers not in (8, 16):
        raise ValueError("L0 requires one, two or four slots and 8 or 16 RoPE workers")
    workers = {
        Role.QKV: list(Q_LEFT + Q_RIGHT),
        Role.MIX: [
            (1, 3),
            (2, 3),
            (0, 3),
            (3, 3),
            (9, 2),
            (10, 2),
            (7, 3),
            (7, 5),
            (7, 0),
            (6, 0),
            (6, 2),
            (7, 2),
            (5, 0),
            (4, 0),
            (7, 4),
            (7, 6),
        ],
        Role.NORM: [(x, y) for y in range(2) for x in (0, 1, 2, 3, 8, 9, 10, 11)],
        Role.RMS: [ROOT],
        Role.POST: [],
        Role.RELAY: RELAYS,
        Role.ROPE: [(i % 8, 8 + i // 8) for i in range(rope_workers)],
    }
    used = [c for cores in workers.values() for c in cores]
    if len(set(used)) != len(used) or not set(used).issubset(GRID):
        raise ValueError("overlapping or out-of-grid L0 worker")
    workers[Role.IDLE] = [c for c in GRID if c not in used]
    return workers


def buffer_plan(rows, rope_workers):
    """(role set, CB, pages, page bytes, alias). Remote accesses require a common L1 base."""
    q, p, n, a, s, h, r = list(Role)[:-1]
    return [
        ((h, q), 6, 80 if rows <= 12 else 160, 2048, 7),  # normalized h, full/half-height views
        ((n,), 6, 10, 2048, 7),
        ((a, n), 4, 1, 4096, None),
        ((n,), 0, 10, 4096, None),
        ((a,), 0, 1, 4096, None),
        ((p,), 0, 4, 4096, None),
        ((q,), 3, 1, 4096, None),
        ((n,), 9, 10, 2048, None),
        ((r,), 9, rows // 6 * (16 // rope_workers), 2048, None),
        ((n, r), 3, 1, 4096, None),
        ((n,), 8, 10, 2048, None),
        # 4 KiB metadata, up to 2*T+U pair reads, 2*T inverse rows in flight.
        ((r,), 8, 2 + (4 * rows + rows // 6 + 15) // 16, 2048, None),
        ((r,), 5, 1, 4096, None),
        ((q,), 10, WEIGHT_PAGES, 1088, None),
    ]


def _buffers(workers, rows, rope_workers):
    import ttnn

    from .program import _cb, _merged_set

    result = []
    for roles, cb, pages, size, alias in buffer_plan(rows, rope_workers):
        cores = _merged_set([xy for role in roles for xy in workers[role]])
        fmt = {4096: ttnn.float32, 2048: ttnn.bfloat16, 1088: ttnn.bfloat8_b}[size]
        if alias is None:
            result.append(_cb(cores, cb, pages, size, fmt))
        else:
            formats = [
                ttnn.CBFormatDescriptor(buffer_index=cb, data_format=fmt, page_size=size),
                ttnn.CBFormatDescriptor(
                    buffer_index=alias, data_format=fmt, page_size=size // 2, tile=ttnn.TileDescriptor(16, 32)
                ),
            ]
            result.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=formats))
    return result


def launch(op, ctrl):
    import ttnn

    from .program import KERNELS, _acc, _cb, _merged_set

    rows, workers = op.rope.T, op.workers
    q, p, n, a, s, h, r, _ = (workers[role] for role in Role)
    grid = _merged_set(GRID)

    def xy(c):
        loc = op.rope.md.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return [int(loc.x), int(loc.y)]

    def rectangle(cores, width):
        x, y = xy(cores[0])
        if any(xy(c) != [x + i % width, y + i // width] for i, c in enumerate(cores)):
            raise ValueError("L0 multicast must not traverse a harvested core")
        return [x, y]

    left, top = rectangle(n[:4] + n[8:12], 4)
    right, y1 = rectangle(n[4:8] + n[12:], 4)
    if y1 != top:
        raise ValueError("L0 needs two aligned norm rectangles")
    handoff = [*xy(n[0]), *rectangle(q[:28], 7), *rectangle(q[28:], 4), *xy(h[0]), *xy(h[1])]
    tail = op.outputs.attn_output
    tensors, rope_ct, rope_args, rope_runtime = op.rope.bindings(ctrl, r, op.row_map)
    compressed = op.outputs.rope[1]
    inverse = [tail.cos, tail.neg_sin, compressed["cos"], compressed["neg_sin"]]
    tensors.extend(inverse[2:])
    read, write, compute = (ttnn.RuntimeArgs() for _ in range(3))
    for role, cores in workers.items():
        for i, (x, y) in enumerate(cores):
            ra, wa = [], []
            rr = wr = int(role)
            if role == Role.QKV:
                ra = [SHARD_ORDER.index((x, y))]
            elif role == Role.MIX:
                ra = [i]
            elif role == Role.NORM:
                ra = wa = [(2 * (i % 8) + i // 8) * 10]
            elif role == Role.RELAY:
                wa = [i, *xy(q[28 * i])]
            elif role == Role.ROPE:
                ra = rope_runtime[i]
            if len(ra) > 9 or len(wa) > 9:
                raise ValueError("runtime arguments overlap the role selector")
            read[x][y] = [*ra, *([0] * (9 - len(ra))), rr]
            write[x][y] = [*wa, *([0] * (9 - len(wa))), wr]
            compute[x][y] = [int(role)]

    writer_args = [("N", [rows] + _acc(tail.x), [tail.x.buffer_address(), op.table.buffer_address(), *handoff])]
    cbs = _buffers(workers, rows, op.rope.cores)
    if op.consumer_controls is not None:
        core = workers[Role.IDLE][0]
        write[core[0]][core[1]] = [1] + [0] * 8 + [int(Role.IDLE)]
        # All workers share one compute binary. Match the existing FP32
        # CB0 tile even though the idle writer only addresses raw bytes.
        cbs.append(_cb(_merged_set([core]), 0, 1, 4096, ttnn.float32))
        pages = (ctrl, *op.consumer_controls)
        writer_args.append(
            ("CTRL", [rows // 6] + [arg for t in pages for arg in _acc(t)], [t.buffer_address() for t in pages])
        )
        tensors.extend(op.consumer_controls)

    defines = [("L0_WEIGHT_PAGES", str(WEIGHT_PAGES))]
    if rows <= 12:
        defines.append(("L0_HALF_ONLY", "1"))

    def kernel(name, rt, config, sections):
        ct, ca, flags = [], [], list(defines)
        for tag, args, common in sections:
            # Each role sees its own arguments inside one shared binary.
            flags.extend([("L0_" + tag + "_CT", str(len(ct))), ("L0_" + tag + "_ARGS", str(len(ca)))])
            ct.extend(args)
            ca.extend(common)
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=ca,
            config=config,
            defines=flags,
        )

    def addresses(*items):
        return [t.buffer_address() for t in items]

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        kernel(
            "front_reader.cpp",
            read,
            ttnn.ReaderConfigDescriptor(),
            [
                ("R", rope_ct, rope_args + addresses(*inverse)),
                ("Q", [], addresses(op.qkv_weight)),
                ("N", _acc(ctrl) + _acc(op.gamma), addresses(ctrl, op.gamma)),
                ("A", [rows, 128, left, right, top, 2] + _acc(ctrl) + _acc(op.inverse), addresses(ctrl, op.inverse)),
                (
                    "S",
                    [rows] + _acc(op.consts) + _acc(ctrl) + _acc(tail.post) + _acc(tail.pre),
                    addresses(op.consts, ctrl, tail.post, tail.comb, tail.pre),
                ),
            ],
        ),
        kernel(
            "front_writer.cpp",
            write,
            ttnn.WriterConfigDescriptor(),
            writer_args,
        ),
        kernel(
            "front_compute.cpp",
            compute,
            cfg,
            [
                ("R", [op.rope.cores], []),
                ("Q", [rows], []),
            ],
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(8)]
    # One [32,32] BF16 shard per Q. The half-height view aliases the
    # first two faces. It does not allocate or move an additional tile.
    out_cb = ttnn.cb_descriptor_from_sharded_tensor(9, op.output)
    out_cb.format_descriptors = [
        *out_cb.format_descriptors,
        ttnn.CBFormatDescriptor(
            buffer_index=8, data_format=ttnn.bfloat16, page_size=1024, tile=ttnn.TileDescriptor(16, 32)
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=[*cbs, out_cb], semaphores=sems)
    tensors += [op.table, op.inverse, op.gamma, op.consts, op.qkv_weight, op.output, *tail]
    ttnn.generic_op(tensors, program)
