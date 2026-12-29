# SPDX-License-Identifier: Apache-2.0
"""Single-program Blackhole schedule for one TP8 rank of Verify 04."""

from pathlib import Path

import ttnn

from .layout import WQB_PAGE, assignment

KERNELS = Path(__file__).with_name("kernels")


def _parameters(md, rows):
    def physical(x, y):
        p = md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return (p.x, p.y)

    jobs, senders = assignment(rows)
    corners = []
    rectangles = ((1, 4), (7, 4))
    for start, width in rectangles:
        x0, y0 = physical(start, 0)
        corners.extend((x0, y0))
    runtime = ttnn.RuntimeArgs()
    relays = [v for point in senders for v in physical(*point)]
    for (x, y), (worker, role, query) in jobs.items():
        params = [worker, role, query]
        runtime[x][y] = params
    return (runtime, relays, corners)


def pipeline_program(op, x, ctrl, pairs, *, draft_cache=None):
    ws = op.ws
    rows = ws.rows
    in_dram = x.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    runtime, senders, corners = _parameters(ws.md, rows)
    shared = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    weight, scales = op.weight, op.gamma
    tensors = [ctrl, ws.qr, pairs, ws.heads, x, weight, scales, op.kv_gamma]
    common = [t.buffer_address() for t in tensors[:5]] + senders + corners
    common.extend((weight.buffer_address(), scales.buffer_address(), op.kv_gamma.buffer_address()))

    def acc(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    args = [rows, int(op.compact_input)] + acc(weight) + acc(pairs) + acc(x) + [int(in_dram)]
    defines = [("QKV_PREFIX", "0")]
    if ws.heads.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
        # The paged MTP attention reader consumes interleaved DRAM pages.
        # Bind its final destination directly, without an L1-to-DRAM copy.
        defines.append(("QKV_HEADS_DRAM", "1"))

    if ws.heads.shape[2] == 25:
        if draft_cache is None:
            raise ValueError("packed Draft queries must publish their own KV rows")
        defines.append(("DRAFT_THREE_QUERIES", "1"))
    if draft_cache is not None:
        if (
            tuple(draft_cache.shape) != (rows // 6, 1, 192, 512)
            or draft_cache.dtype != ttnn.bfloat16
            or draft_cache.layout != ttnn.TILE_LAYOUT
            or draft_cache.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("expected one 192-row MTP cache page per slot")
        tensors.append(draft_cache)
        common.append(draft_cache.buffer_address())
        defines.append(("QKV_DRAFT_BLOCK", "1"))

    def kernel(file, config, compute=False):
        shared_args = [] if compute else common
        options = list(defines)
        descriptor = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / (file + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=shared,
            config=config,
            runtime_args=runtime,
            compile_time_args=[rows] if compute else args,
            common_runtime_args=shared_args,
        )
        descriptor.defines = options
        return descriptor

    kernels = [
        kernel(
            "pipeline_reader",
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ),
        kernel(
            "pipeline_writer",
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        ),
        kernel(
            "pipeline_compute",
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
            compute=True,
        ),
    ]

    def cb(idx, n, dtype=ttnn.bfloat16, size=2048):
        return ttnn.CBDescriptor(
            total_size=n * size,
            core_ranges=shared,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)],
        )

    act = ttnn.CBDescriptor(
        total_size=81920,
        core_ranges=shared,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048),
            ttnn.CBFormatDescriptor(
                buffer_index=5, data_format=ttnn.bfloat16, page_size=1024, tile=ttnn.TileDescriptor(16, 32)
            ),
        ],
    )
    if rows == 24:
        act = cb(0, 40)
    cbs = [act, cb(1, 80, ttnn.bfloat8_b, WQB_PAGE), cb(3, 3), cb(2, 2), cb(4, 2)]
    sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=shared, initial_value=0) for i in range(6)]
    return (tensors, kernels, cbs, sem)
