# SPDX-License-Identifier: Apache-2.0
"""Map one local 288-wide expert slice to nine compute cores and three input producers."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from .mesh_scatter import all_x_cores, pack, packet_cores, spread_cores, tensor_args, topology

DIR = Path(__file__).resolve().parent


def buffers(core, workers, helpers, tiles, jobs, short):
    bf16, bf8, bf4, uint = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32
    schedule = ((16 + 3 * jobs + 15) // 16) * 64
    # X is multicast to the nine compute cores. Every core in the row
    # must allocate its X buffer first, at the same L1 address.
    specs = [
        (core, 0, tiles * (48 if short else 32), 1088, bf8),
        (core, 15, 1, schedule + 2 * 1536 + 384, uint),
        (workers, 1, 320 if short else 160, 576, bf4),
        (workers, 2, 320 if short else 160, 576, bf4),
        (workers, 3, 400 if short else 200, 576, bf4),
        (workers, 6, tiles, 1088, bf8),
        (workers, 9, 20, 4096, ttnn.float32),
        (workers, 12, 10 * tiles, 1088, bf8),
        (helpers, 16, 128, 2048, bf16),
        (helpers, 20, 128, 1088, bf8),
    ]
    cbs = [circular_buffer(grid, idx, pages, size, dtype) for grid, idx, pages, size, dtype in specs]
    cbs.append(circular_buffer(helpers, 14, 32 * tiles, 64, uint))
    return cbs


def row_experts(parts, shared, gate_up, down):
    """Run all routed 288-wide slices. One row of nine compute cores is fed by three producers."""
    x, mapping, counts, offsets, _ = parts
    mesh = x.device()
    chunk = shared.max_per_expert
    short = chunk == 1024
    groups = 10  # One physical row per independent expert queue.
    route = topology(mesh)
    compact = route.with_verify
    wide = short and not compact
    # Two tile rows fit beside the larger X table on a shared mesh.
    # With one Gate/Up buffer, reuse=1 leaves the short-lane order intact.
    tiles = 2 if compact and not short else 3
    reuse = (1 if compact else 0) if short else 8
    # At most ceil(6 * chunk / window) + 95 windows, before
    # assigning chains to the least loaded of the ten worker rows.
    total = (chunk * 6 + 32 * tiles - 1) // (32 * tiles) + 95
    jobs = (total + groups - 1) // groups + reuse
    assert 16 + 3 * jobs <= 512 and chunk in (1024, 5120)
    ckc = shared.ckc
    if ckc.math_fidelity != ttnn.MathFidelity.LoFi or ckc.math_approx_mode:
        raise ValueError("EP4 routed Prefill requires LoFi and exact math")
    assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.ROW_MAJOR_LAYOUT
    assert x.memory_config().buffer_type == ttnn.BufferType.L1
    assert x.memory_config().shard_spec.shape[0] == (256 if short else 864 if compact else 1024)
    assert mapping.dtype == ttnn.uint32 and mapping.shape[-1] == 512
    inputs = [mapping, counts, shared.gidx, offsets, gate_up, down]
    capacity = mapping.shape[0] * 32
    assert capacity >= chunk * 6 + 95 * 32
    capacity = (capacity + 255) // 256 * 256
    # Retain the local Down contribution at full precision. Each worker
    # packs [32,640] in natural row order before publishing the valid rows.
    out = ttnn.empty(
        [capacity, 5120],
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def span(first, last):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(first, 0), ttnn.CoreCoord(last, groups - 1))])

    tensors = [*inputs, x, out]
    key = ("fp32-experts", chunk, capacity)
    if route.replay(key, tensors):
        return out
    all_cores, workers, helpers = span(0, 11), span(0, 8), span(9, 11)
    cores, _ = spread_cores() if short else all_x_cores() if compact else packet_cores(160)
    extra = [x.buffer_address(), *(pack(mesh.worker_core_from_logical_core(c)) for c in cores)]
    cbs = buffers(all_cores, workers, helpers, tiles, jobs, wide)
    reader, writer, compute = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for y in range(groups):
        row = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(12)]
        assert len({p.y for p in row}) == 1
        bounds = [row[0].x, row[8].x, row[0].y, *(p.x for p in row[9:])]
        for col in range(12):
            reader[col][y] = [col, y]
            writer[col][y] = [col, *bounds]
            if col < 9:
                writer[col][y].extend(p.x for p in row[:9])
                compute[col][y] = [col]

    def io(name, config, args, tensors, common):
        flags = [("REUSE", str(reuse))] if reuse else []
        if name == "reader":
            if short:
                flags.append(("DISTRIBUTE_X", "1"))
            elif compact:
                flags.append(("SPREAD_LONG", "1"))
            if not wide:
                flags.append(("PIPE_WEIGHTS", "1"))
        runtime = [*(t.buffer_address() for t in tensors), *common]
        if wide and name == "writer":
            # On short requests the reader can keep both Gate/Up slots full
            # while the writer fetches Down on the other NoC.
            flags.append(("WRITER_DOWN", str(len(runtime))))
            tensors = [*tensors, down]
            runtime.append(down.buffer_address())
        return ttnn.KernelDescriptor(
            kernel_source=str(DIR / f"row_ffn_{name}.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores,
            compile_time_args=[tiles, jobs, groups, *tensor_args(tensors)],
            runtime_args=args,
            common_runtime_args=runtime,
            defines=flags,
            config=config,
        )

    def trisc(fp32):
        return ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=fp32,
            dst_full_sync_en=fp32,
            math_approx_mode=False,
        )

    kernels = [
        io("reader", ttnn.ReaderConfigDescriptor(), reader, inputs, extra),
        io("writer", ttnn.WriterConfigDescriptor(), writer, [out], []),
        ttnn.KernelDescriptor(
            kernel_source=str(DIR / "row_ffn_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            compile_time_args=[tiles],
            runtime_args=compute,
            config=trisc(True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(DIR / "row_ffn_tilize.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=helpers,
            config=trisc(False),
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(13)]
    # Only the double-buffered short lane reads Down from the writer.
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    route.launch(key, tensors, program, len(tensors) + int(wide))
    return out
