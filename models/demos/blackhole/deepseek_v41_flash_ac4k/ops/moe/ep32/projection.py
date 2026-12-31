# SPDX-License-Identifier: Apache-2.0
"""Gate/Up and Down on complete local experts. The dynamic prefix table is in units of 32 rows."""

import ttnn

from ...buffers import circular_buffer
from .panels import COUNT
from .program import DIR, buffer, dispatch, run

BF16, BF8, BF4, F32, U32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32, ttnn.uint32
WORK = (15, 1, 64, U32)


def inputs(x, counts, tokens):
    cap = int(tokens.shape[-2]) * 32
    packed = buffer(x.device(), (1, 1, cap, 5120), BF8, True)
    run(
        "gather",
        [x, counts, tokens, packed],
        [],
        [WORK, (14, 1, 128, U32), (0, 64, 2048, BF16), (16, 64, 1088, BF8)],
        fp32=False,
    )
    return packed


def _program(x, counts, weight, y, down, shared, staged):
    mesh = x.device()
    contiguous = weight.dtype == ttnn.uint8
    if down:
        nx, ny, lanes, ct, k = 10, 10, 5, 8, 72
    elif shared or contiguous:
        nx, ny, lanes, ct, k = 12, 9, 3, 2, 160
    else:
        nx, ny, lanes, ct, k = 12, 9, 6, 4, 160
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    xa, dt = (2048, BF16) if shared else (1088, BF8)
    wb, wt = (1088, BF8) if shared else (576, BF4)
    target = y.dtype
    data = [x, counts, weight, y]
    if staged is not None:
        data.append(staged)
    args = ttnn.RuntimeArgs()
    points = [[mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, j)) for i in range(nx)] for j in range(ny)]
    xs = [q.x for q in points[0]]
    ys = [q[0].y for q in points]
    if xs != sorted(set(xs)) or ys != list(range(ys[0], ys[0] + ny)):
        raise ValueError("EP32 requires a rectangular Blackhole worker grid")
    # Each x coordinate selects a row lane. The y coordinates of each
    # physical column share a ping-pong input buffer. Adjacent x lanes
    # share the same expert's full-K panel for one output group.
    for j in range(ny):
        for i in range(nx):
            start = i // lanes * lanes
            args[i][j] = [
                i % lanes,
                i // lanes * ny + j,
                xs[i],
                ys[j],
                xs[start],
                xs[start + lanes - 1],
                xs[start + j % lanes],
                ys[0],
                ys[-1],
                ys[i % ny],
            ]
    compile_args = [
        int(down),
        int(shared),
        ct,
        lanes,
        ny,
        int(contiguous),
        *(a for t in data for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()),
    ]
    runtime = [t.buffer_address() for t in data]

    def kernel(name, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(DIR / (name + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=compile_args,
            common_runtime_args=runtime,
            runtime_args=args,
            config=config,
            defines=[("TEMPORARY_EXPERTS", str(COUNT))]
            if staged is not None
            else [("RESIDENT_EXPERTS", str(1 if shared else int(weight.shape[1])))],
        )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if shared else ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=True,
    )
    kernels = [
        kernel("project_read", ttnn.ReaderConfigDescriptor()),
        kernel("project_write", ttnn.WriterConfigDescriptor()),
        kernel("project_compute", cfg),
    ]
    # Every row lane advances the ping-pong index together, including
    # lanes that an expert with little work does not use for computation.
    capacity = (2 if contiguous else 1) * k * ct
    specs = [
        (0, 2 * k, xa, dt),
        (1, capacity, wb, wt),
        (14, 1, 64, U32),
        (15, 1, 128 if staged is not None else 64, U32),
        (16, 2 * ct, 4096 if down else xa, target),
    ]
    if not down:
        specs.append((2, capacity, wb, wt))
    cbs = [circular_buffer(grid, *spec) for spec in specs]
    sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(4)]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)


def project(x, counts, weight, down, *, shared=False, staged=None, target_buffer=None):
    """One program per projection. Gate, Up and clamped SwiGLU share FP32 DEST."""
    if weight.dtype == ttnn.uint8 and not shared:
        local = int(weight.shape[1])
        if local not in (12, 13) or (staged is not None and local != 12):
            raise ValueError("Temporary expert panels require native 12-slot weights")
        expected = (1, local, 1440 if down else 2880, 4608)
        if tuple(weight.shape) != expected or weight.layout != ttnn.ROW_MAJOR_LAYOUT or x.dtype != BF8:
            raise ValueError("Unexpected contiguous BFP4_B panel shape")
    elif x.dtype != (BF16 if shared else BF8) or weight.dtype != (BF8 if shared else BF4):
        raise ValueError("Incorrect activation or parameter format for the expert")
    shape = (1, 1, x.shape[2], 5120 if down else 2304)
    if target_buffer is None:
        y = buffer(x.device(), shape, F32 if down else x.dtype, shared or not down)
    else:
        if (
            shared
            or down
            or tuple(target_buffer.shape) != shape
            or target_buffer.dtype != BF8
            or target_buffer.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("The reserved tensor must match the routed Gate/Up result")
        y = target_buffer
    args = [x, counts, weight, y]
    if staged is not None:
        args.append(staged)
    dispatch(("project", down, shared), args, 3, lambda: _program(x, counts, weight, y, down, shared, staged))
    return y


def experts(x, counts, tokens, weights):
    return project_rows(inputs(x, counts, tokens), counts, weights)


def project_rows(packed, counts, weights, staged=None, *, intermediate=None):
    gu, down = weights
    options = {} if staged is None else {"staged": staged}
    act = project(packed, counts, gu, False, target_buffer=intermediate, **options)
    ttnn.deallocate(packed)
    y = project(act, counts, down, True, **options)
    ttnn.deallocate(act)
    return y
