# SPDX-License-Identifier: Apache-2.0
"""Schedule the single-slot shared expert on workers disjoint from the EP4 router."""

from pathlib import Path
from typing import NamedTuple

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as swiglu

from ..attn_front.front import _merged_set
from ..buffers import circular_buffer
from ..draft_router import ROOT as DRAFT_KERNELS

KERNELS = Path(__file__).with_name("shared_verify_kernels")
# Ordered by output tile. The router uses x=3..10 in rows 0..2,
# x=3..8 in rows 3..4, and the EP senders (0,8) and (1,8).
GATE_UP = [(x, y) for y in range(6) for x in range(3)]
ACT = [(x, 6) for x in range(9)]
DOWN = [(x, y) for y, lo, hi in ((9, 0, 12), (8, 2, 12), (7, 0, 12), (5, 4, 10)) for x in range(lo, hi)]


class SharedProjection(NamedTuple):
    inputs: tuple
    output: ttnn.Tensor
    program: ttnn.ProgramDescriptor


def supported(layer):
    """Match the model's shared weights, activation boundaries and FP32 spill schedule."""
    return (
        swiglu.enabled()
        and layer.ic == 288
        and layer.pc1 is not None
        and layer.pc2 is not None
        and layer.pc1.in0_block_w == 32
        and layer.pc2.in0_block_w == 9
        and layer.w01.dtype == layer.w2.dtype == ttnn.bfloat8_b
        and layer.mid_dtype == layer.out_dtype == ttnn.bfloat16
        and layer.ckc.fp32_dest_acc_en
        and not layer.ckc.packer_l1_acc
        and not layer.ckc.math_approx_mode
        and layer.ckc.math_fidelity == ttnn.MathFidelity.HiFi4
    )


def prepare(h, layer, partial):
    """Return descriptors only. FusedFront dispatches them in the same program as the router."""
    mesh = h.device()

    def target(point):
        p = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*point))
        return p.x | (p.y << 16)

    gu, activation, down = map(_merged_set, (GATE_UP, ACT, DOWN))
    all_workers = _merged_set(GATE_UP + ACT + DOWN)
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_workers, initial_value=0) for i in range(10)]
    bf, fp, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
    # One six-row user fits in two eight-row faces. Model weights
    # remain standard 32x32 BFP8_B tiles. CB12 keeps every FP32 bit.
    def tiles(workers, index, count, dtype=bf):
        size = 1024 if dtype == fp else 512
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index, data_format=dtype, page_size=size, tile=ttnn.TileDescriptor(8, 32)
        )
        return ttnn.CBDescriptor(total_size=size * count, core_ranges=workers, format_descriptors=[fmt])

    # Direct transfers between workers use the same CB address on both ends.
    cbs = [
        tiles(_merged_set(GATE_UP + ACT), 0, 1),
        tiles(_merged_set(GATE_UP + ACT), 1, 1),
        tiles(_merged_set(ACT + DOWN), 2, 9),
        *[tiles(activation, i, 1) for i in (3, 4, 5)],
        tiles(gu, 10, 160),
        circular_buffer(gu, 11, 160, 1088, b8),
        tiles(gu, 12, 1, fp),
        tiles(gu, 13, 1),
        circular_buffer(down, 19, 36, 1088, b8),
        tiles(down, 20, 4),
    ]
    kernels = []

    def compute(unpack=(), *, projection=True):
        cfg = (
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            )
            if projection
            else ttnn.ComputeConfigDescriptor()
        )
        if unpack:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in unpack:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
        return cfg

    def add(path, workers, sites, config, fields=None, ct=(), tensors=()):
        runtime = ttnn.RuntimeArgs()
        if fields is not None:
            for i, (x, y) in enumerate(sites):
                runtime[x][y] = fields(i)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(path),
                core_ranges=workers,
                compile_time_args=[
                    *ct,
                    *[a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
                ],
                common_runtime_args=[t.buffer_address() for t in tensors],
                runtime_args=runtime,
                config=config,
            )
        )

    rd, wr = ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor
    add(KERNELS / "activation.cpp", gu, GATE_UP, wr(), lambda i: [target(ACT[i % 9]), i // 9, i], tensors=[h])
    add(DRAFT_KERNELS / "fetch.cpp", gu, GATE_UP, rd(), lambda i: [i], [11, 18, 1088], [layer.w01])
    add(KERNELS / "gate_up.cpp", gu, GATE_UP, compute([12]))
    add(DRAFT_KERNELS / "join.cpp", activation, ACT, rd())
    add(
        Path(swiglu.KDIR) / "sg_compute.cpp",
        activation,
        ACT,
        compute([0, 1, 4, 5], projection=False),
        lambda _: [1],
        [0, 1, 3, 4, 5, swiglu.f32_bits(layer.limit), swiglu.f32_bits(-layer.limit)],
    )
    peers = [target(p) for p in DOWN]
    add(DRAFT_KERNELS / "act.cpp", activation, ACT, wr(), lambda i: [i, len(peers), *peers])
    # Read Down weights on the other NoC while Gate/Up and routing
    # read their weights. Down still waits for all nine activation panels.
    reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
    writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
    add(DRAFT_KERNELS / "down_read.cpp", down, DOWN, reader, lambda i: [i], tensors=[layer.w2])
    add(DRAFT_KERNELS / "down_write.cpp", down, DOWN, writer, lambda i: [i], tensors=[partial])
    add(DRAFT_KERNELS / "down.cpp", down, DOWN, compute())
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores)
    return SharedProjection((h, layer.w01, layer.w2), partial, program)


def join(front, shared):
    inputs, router = front
    branch = shared.program
    program = ttnn.MeshProgramDescriptor()
    for region, desc in router:
        program[region] = ttnn.ProgramDescriptor(
            kernels=[*desc.kernels, *branch.kernels],
            cbs=[*desc.cbs, *branch.cbs],
            semaphores=[*desc.semaphores, *branch.semaphores],
        )
    return [*inputs, *shared.inputs, shared.output], program
