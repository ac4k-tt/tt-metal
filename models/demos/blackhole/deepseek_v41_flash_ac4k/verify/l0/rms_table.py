# SPDX-License-Identifier: Apache-2.0
"""Build one FP32 inverse norm per frozen embedding row outside the Verify trace."""

import ttnn

from .program import KERNELS, _acc, _bits, _cb, _merged_set


def build_inverse_table(md, table, eps, setup_grid, *, resident=False):
    # A worker consumes 32 complete rows at a time. No inter-core reductions.
    grid = setup_grid if setup_grid is not None else _merged_set([(x, y) for y in range(4) for x in range(8)])
    cores = ttnn.corerange_to_cores(grid, row_wise=True)
    groups = table.shape[0] // 32
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([groups, 32]),
        ttnn.float32,
        ttnn.ROW_MAJOR_LAYOUT,
        md,
        ttnn.L1_MEMORY_CONFIG if resident else ttnn.DRAM_MEMORY_CONFIG,
    )
    runtime = ttnn.RuntimeArgs()
    for i, core in enumerate(cores):
        start, end = groups * i // len(cores), groups * (i + 1) // len(cores)
        runtime[core.x][core.y] = [start, end]
    bf, fp = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(grid, idx, count, 2048 if fmt == bf else 4096, fmt)
        for idx, count, fmt in (
            (20, 160, bf),
            (3, 160, bf),
            (2, 1, fp),
            (4, 5, fp),
            (5, 1, fp),
            (6, 1, fp),
            (21, 1, fp),
        )
    ]

    def kernel(file, config, args, *buffers):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / file),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=args,
            runtime_args=runtime,
            config=config,
            common_runtime_args=[b.buffer_address() for b in buffers],
        )

    kernels = [
        kernel("rms_setup_reader.cpp", ttnn.ReaderConfigDescriptor(), _acc(table), table),
        kernel("rms_setup_writer.cpp", ttnn.WriterConfigDescriptor(), _acc(out), out),
        kernel(
            "rms_compute.cpp",
            ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
            [_bits(eps * 5120)],
        ),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    ttnn.generic_op([table, out], prog)
    return out
