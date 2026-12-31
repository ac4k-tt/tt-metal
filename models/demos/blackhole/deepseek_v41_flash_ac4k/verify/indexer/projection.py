# SPDX-License-Identifier: Apache-2.0
"""WiQ with one weight stream per worker and a K-major, bank-interleaved tile layout."""

from pathlib import Path

import ttnn

from .key_routes import key_releases
from .qr_groups import panels, publication_mask

KERNELS = Path(__file__).parent / "kernels"


def product_defines(rows):
    """Trim only whole physical bands outside all reserved six-row slots."""
    return [("PROJECTION_RELEASE", "1"), ("PROJECTION_ROWS", str(max(16, (rows + 7) // 8 * 8)))]


def core_set(coords):
    by_y = {}
    for x, y in coords:
        by_y.setdefault(y, []).append(x)
    ranges = []
    for y, xx in sorted(by_y.items()):
        xs = sorted(xx)
        lo = hi = xs[0]
        for x in xs[1:]:
            if x != hi + 1:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(lo, y), ttnn.CoreCoord(hi, y)))
                lo = x
            hi = x
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(lo, y), ttnn.CoreCoord(hi, y)))
    return ttnn.CoreRangeSet(ranges)


def placement(md, workers):
    anchors = [
        [(p.x, p.y) for p in ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(md, noc)] for noc in (0, 1)
    ]
    grid = md.compute_with_storage_grid_size()
    available = {(x, y) for y in range(grid.y) for x in range(grid.x)}
    result = []
    for lane in range(workers // 8):
        noc = lane % 2
        for bank in range(8):
            x, y = anchors[noc][bank]
            c = min(available, key=lambda p: (abs(p[0] - x) + abs(p[1] - y), abs(p[1] - y), p))
            available.remove(c)
            result.append((c, bank, lane, noc))
    return result


def kernel(file, cores, config, args, rt, common=(), defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / file),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        config=config,
        compile_time_args=list(args),
        runtime_args=rt,
        common_runtime_args=list(common),
        defines=list(defines),
    )


def cb(cores, index, count, size, dtype):
    return ttnn.CBDescriptor(
        total_size=count * size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
    )


def dm(proc, noc):
    return ttnn.DataMovementConfigDescriptor(
        processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[proc],
        noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[noc],
    )


def math_config(*, full=False):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False, dst_full_sync_en=full
    )


def descriptors(work, qr, weight, out, post, notify, pre_meta, stage_gate, key_targets):
    workers = len(work)
    chunks, packets, cols = 20, 1, 4
    if (
        workers != 32
        or tuple(stage_gate.shape) != (1, 1, 5120, 32)
        or stage_gate.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        or stage_gate.dtype != ttnn.bfloat16
    ):
        raise ValueError("expected a 160-tile BF16 gate matrix in DRAM and all 32 WiQ streams")
    releases = key_releases(key_targets, workers)
    weight_flags = [("STREAM_QUERY", "1"), ("STREAM_PRESORT", "1"), ("DENSE_SCORES", "1")]
    defines = [
        *weight_flags,
        ("REUSE_SORT", "1"),
        ("QUERY_BANDS", str((qr.shape[-2] + 3) // 4)),
        ("QR_PUBLISH", str(publication_mask(chunks, 2))),
    ]
    coords = {}
    for p, *_ in work:
        n = qr.device().worker_core_from_logical_core(ttnn.CoreCoord(*p))
        coords[p] = (n.x, n.y)
    shared = panels(work, coords)
    group = core_set((c for c, *_ in work))
    projection_args = ttnn.RuntimeArgs()
    kernels = []
    # Each ranker notifies at most four heads, even for an idle row.
    # B4 has only six rankers. The other eight heads still project Q,
    # then publish an empty local sort header in read_for_sort().
    sort_rows = min(workers, 4 * int(qr.shape[-2]))
    for side in (0, 1):
        assigned = [(c, b, i) for c, b, i, route in work if side == route]
        cores = core_set((c for c, _, _ in assigned))
        rd, wr = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
        for (x, y), bank, lane in assigned:
            vc = (bank + lane // 2) % 4
            rd[x][y] = [bank, lane, vc, *notify, *releases[lane * 8 + bank]]
            wr[x][y] = [lane * 8 + bank, *notify, *shared[x, y]]
        weight_ct = [
            cols,
            chunks,
            packets,
            0,
            sort_rows,
            *ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        ]
        weight_common = [
            weight.buffer_address(),
            0,
            stage_gate.buffer_address(),
            out.buffer_address(),
            qr.shape[-2],
        ]
        kernels.append(kernel("project_weight.cpp", cores, dm(0, side), weight_ct, rd, weight_common, weight_flags))
        ct = [
            cols,
            chunks,
            *ttnn.TensorAccessorArgs(qr).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        ]
        common = [qr.buffer_address(), out.buffer_address(), 0]
        for tensor in post:
            ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
            common.append(tensor.buffer_address())
        common.append(qr.shape[-2])
        kernels.append(kernel("project_io.cpp", cores, dm(1, 1 - side), ct, wr, common, defines))
    cbs = [cb(group, 1, cols * 40, 1088, ttnn.bfloat8_b)]
    cbs.append(cb(group, 0, 40, 2048, ttnn.bfloat16))
    cbs += [cb(group, 2, 6, 2048, ttnn.bfloat16), cb(group, 17, cols, 2048, ttnn.bfloat16)]
    control = ttnn.cb_descriptor_from_sharded_tensor(24, pre_meta)
    cbs.extend([control, cb(group, 25, 4, 2048, ttnn.bfloat16), cb(group, 26, 4, 4096, ttnn.uint32)])
    kernels.append(
        kernel(
            "project_mm.cpp",
            group,
            math_config(full=True),
            [cols, chunks],
            projection_args,
            defines=[*defines, *product_defines(qr.shape[-2])],
        )
    )
    return (kernels, cbs)
