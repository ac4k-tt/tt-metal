# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Five-way key split with the page table and KV updates in the same program."""

import math
from pathlib import Path

import ttnn

QK_SCALE = 1 / math.sqrt(512)


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _core_set(n, gx):
    rngs, r = [], 0
    while n > 0:
        w = min(n, gx)
        rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, r), ttnn.CoreCoord(w - 1, r)))
        n -= w
        r += 1
    return ttnn.CoreRangeSet(rngs)


def _bits(f):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


def attention(x, case):
    q, kv, sink = (x["q"], x["pool"], x["sink"])
    md = q.device()
    S, D, H, W = (int(q.shape[1]), 512, 32, 4)
    ratio, offset = (case["ratio"], case["offset"])
    pages = int(x["table"].shape[-1])
    physical_pages = case.get("page_count", case["ring_base"] // 320)
    if not 0 < physical_pages * 320 <= case["ring_base"] or case["ring_base"] + S // 6 * 288 > kv.shape[-2]:
        raise ValueError("KV pool is too small for compressed pages and the layer ring")
    if kv.dtype != ttnn.fp8_e4m3:
        raise ValueError("Verify attention requires the FP8 E4M3 KV pool")
    if S not in (6, 12, 24) or not 1 <= pages <= 8193:
        raise ValueError("expected one, two or four Verify slots and up to 1M tokens plus one lookahead page")
    topk = 640 if ratio else 128
    grid = md.compute_with_storage_grid_size()
    if S * 5 > grid.x * grid.y:
        raise ValueError(f"{S} rows x {5} workers do not fit in grid {grid}")
    cores = [(i % grid.x, i // grid.x) for i in range(S * 5)]
    core_set = _core_set(S * 5, grid.x)
    out = x["out"]
    if (
        tuple(out.shape) != (1, H, S, D)
        or out.dtype != ttnn.bfloat16
        or out.layout != ttnn.ROW_MAJOR_LAYOUT
        or (out.memory_config() != ttnn.DRAM_MEMORY_CONFIG)
    ):
        raise ValueError("bad Attention fixed output")
    DHt = vDHt = 16
    Skt, Sqt, TILE, kv_b = (4, 1, 2048, 1)
    k_chunk, k_in_tile, k_in_df, bf = (128, 1088, ttnn.bfloat8_b, ttnn.bfloat16)
    out_rows, qface, scale, approx, qsb = (9, 1024, QK_SCALE, False, 1)
    (
        Q_RM,
        Q_IN,
        K_RM,
        K_IN,
        NEGINF,
        MASK_PART,
        SCALE,
        QK_IM,
        MAX_A,
        MAX_B,
        SUM_A,
        SUM_B,
        OUT_A,
        OUT_B,
        CORR,
        OUT_IM,
        OUT_RM,
        IDX,
        CTRL,
        COL_ID,
        RECIP,
        KREQ,
        KACK,
        K_ROPE_RM,
        K_SCALE_BC,
        K_LAT_T,
        K_ROPE_T,
        SINK,
        SINK_SCR,
        RECV_O,
        RECV_M,
        RECV_S,
        MA,
        _,  # CB33 is unused
        CORR_R,
    ) = range(35)

    def cb(i, page, n, df):
        formats = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=page)]
        desc = ttnn.CBDescriptor(total_size=page * n, core_ranges=core_set, format_descriptors=formats)
        return desc

    nrecv = 5
    cbs = [
        cb(Q_RM, D * 2, 1, bf),
        cb(Q_IN, TILE, Sqt * DHt, bf),
        cb(K_RM, D * kv_b, k_chunk, kv.dtype),
        cb(K_IN, k_in_tile, Skt * DHt, k_in_df),
        cb(NEGINF, TILE, 1, bf),
        cb(MASK_PART, TILE, 1, bf),
        cb(SCALE, TILE, 1, bf),
        cb(QK_IM, TILE, Sqt * Skt, bf),
        cb(MAX_A, TILE, Sqt, bf),
        cb(MAX_B, TILE, Sqt, bf),
        cb(SUM_A, TILE, Sqt, bf),
        cb(SUM_B, TILE, Sqt, bf),
        cb(OUT_A, TILE, Sqt * vDHt, bf),
        cb(OUT_B, TILE, Sqt * vDHt, bf),
        cb(CORR, TILE, Sqt, bf),
        cb(OUT_IM, TILE, Sqt * vDHt, bf),
        cb(OUT_RM, TILE, Sqt * vDHt, bf),
        cb(IDX, topk * 4 + 0, 1, bf),
        cb(CTRL, 32, 2, bf),
        cb(COL_ID, TILE, 1, bf),
        cb(RECIP, TILE, 1, bf),
        cb(KREQ, 32, 2, bf),
        cb(KACK, 16, 4, bf),
        cb(SINK, TILE, Sqt, bf),
        cb(SINK_SCR, H * 2, 1, bf),
        cb(RECV_O, TILE, nrecv * W, bf),
        cb(RECV_M, TILE, nrecv * Sqt, bf),
        cb(RECV_S, TILE, nrecv * Sqt, bf),
        cb(MA, TILE, 1, bf),
        cb(CORR_R, TILE, nrecv, bf),
    ]
    reader_ct = [S, topk, k_chunk, D, K_RM, MASK_PART, IDX, CTRL, kv_b, KREQ, KACK, 5, Q_IN, qface] + _acc(q) + _acc(kv)
    writer_ct = (
        [
            S,
            vDHt,
            OUT_RM,
            SCALE,
            COL_ID,
            NEGINF,
            2,
            kv_b,
            IDX,
            KREQ,
            KACK,
            SINK,
            SINK_SCR,
            5,
            RECV_O,
            RECV_M,
            RECV_S,
            OUT_A,
            OUT_B,
            MAX_A,
            MAX_B,
            SUM_A,
            SUM_B,
            H,
            D,
            W,
            out_rows,
            1,
        ]
        + _acc(out)
        + _acc(kv)
        + _acc(sink)
    )
    compute_ct = [
        H,
        DHt,
        vDHt,
        Skt,
        _bits(scale),
        Q_RM,
        Q_IN,
        K_RM,
        K_IN,
        NEGINF,
        MASK_PART,
        SCALE,
        QK_IM,
        MAX_A,
        MAX_B,
        SUM_A,
        SUM_B,
        OUT_A,
        OUT_B,
        CORR,
        OUT_IM,
        OUT_RM,
        CTRL,
        COL_ID,
        RECIP,
        0,
        K_ROPE_RM,
        K_SCALE_BC,
        K_LAT_T,
        K_ROPE_T,
        int(approx),
        qsb,
        0,
        1,
        SINK,
        5,
        RECV_O,
        RECV_M,
        RECV_S,
        MA,
        CORR_R,
        W,
    ]
    # Keep the tensor accessor stride intact. The service reserves a final lookahead page.
    scratch = ((pages * 4 + 63) & ~63) + 4096
    cbs.extend([cb(35, 1536, 1, bf), cb(36, scratch, 1, bf)])
    r_off, w_off = (len(reader_ct), len(writer_ct))
    reader_ct += [ratio, offset, pages, 36, physical_pages]
    writer_ct += [ratio, offset, int(case["source"]), pages, 35, 5, S, physical_pages]
    for name in ("ctrl", "table", "ids"):
        reader_ct += _acc(x[name])
    for name in ("q", "lat", "ctrl", "table", "pool"):
        writer_ct += _acc(x[name])
    rt_r, rt_w, rt_c = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
    xy = []
    for cx, cy in cores:
        phys = md.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        xy.extend([phys.x, phys.y])
    for i, (cx, cy) in enumerate(cores):
        t, g = divmod(i, 5)
        a = 2 * 5 * t
        first_merger = a
        b = 2 * 5 * (t // 6) * 6
        rt_r[cx][cy] = [t, g] + xy[a : a + 2 * 5]
        rt_w[cx][cy] = [t, g] + xy[first_merger : first_merger + 8] + xy[b : b + 12 * 5]
        rt_c[cx][cy] = [t, g]

    def descriptor(role, off, ct, rt, args, config):
        path = str(Path(__file__).with_name(role + ".cpp"))
        return ttnn.KernelDescriptor(
            kernel_source=path,
            defines=[("AC4K_ARGS", str(off))],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=args,
            config=config,
        )

    addr = {k: v.buffer_address() for k, v in x.items()}
    reader = descriptor(
        "reader",
        r_off,
        reader_ct,
        rt_r,
        [addr["q"], addr["pool"], addr["ctrl"], addr["table"], addr["ids"], case["ring_base"]],
        ttnn.ReaderConfigDescriptor(),
    )
    writer = descriptor(
        "writer",
        w_off,
        writer_ct,
        rt_w,
        [
            out.buffer_address(),
            addr["pool"],
            addr["sink"],
            addr["q"],
            addr["lat"],
            addr["ctrl"],
            addr["table"],
            addr["pool"],
            case["ring_base"],
        ],
        ttnn.WriterConfigDescriptor(),
    )
    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[K_RM] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute_args = []
    compute = descriptor("compute", 0, compute_ct, rt_c, compute_args, cc)
    nsems = 9
    prog = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        cbs=cbs,
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(nsems)],
    )
    inputs = [q, kv, x["lat"], x["ctrl"], x["table"], x["ids"], sink]
    ttnn.generic_op(inputs + [out], prog)
    return out
