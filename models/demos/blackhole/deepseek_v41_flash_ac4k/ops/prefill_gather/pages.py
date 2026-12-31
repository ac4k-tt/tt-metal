# SPDX-License-Identifier: Apache-2.0
"""Dual-RISC page transfers on the Blackhole 12 by 10 worker grid."""

from pathlib import Path

import ttnn

from ..buffers import circular_buffer
from ..moe.ep32.program import dispatch


def transfer(name, tensors, args, pages):
    dispatch((name, *args, pages), tensors, 2, lambda: _program(name, tensors, args, pages))


def _program(name, tensors, args, pages):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    ids = ttnn.RuntimeArgs()
    for i in range(120):
        ids[i % 12][i // 12] = [i]
    ct = [120, *args, *(a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args())]
    rt = [t.buffer_address() for t in tensors]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).parent / (name + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            config=config,
            compile_time_args=ct,
            common_runtime_args=rt,
            runtime_args=ids,
            defines=[("SIDE", str(i))],
        )
        for i, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()))
    ]
    return ttnn.ProgramDescriptor(
        kernels=kernels, cbs=[circular_buffer(grid, i, pages, 64, ttnn.uint32) for i in range(2)]
    )
