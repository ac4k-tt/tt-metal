# SPDX-License-Identifier: Apache-2.0
"""Prefill routing on the model's eight-bank Verify projection and FP32 ranking bias."""

import struct
from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import router

from ...buffers import circular_buffer
from .mesh_scatter import tensor_args, topology

_IO = str(Path(__file__).with_suffix(".cpp"))
_PROJECT = str(Path(router.__file__).with_name("mhc_kernels") / "router_mm_compute.cpp")


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _band(rows):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, rows - 1))])


def _layout(mesh, height):
    points = [[mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(12)] for y in range(10)]
    xs = [v.x for v in points[0]]
    ys = [row[0].y for row in points]
    # The worker columns can skip non-Tensix columns. Every multicast
    # still needs a rectangular group with monotone endpoints.
    if (
        xs != sorted(set(xs))
        or ys != sorted(set(ys))
        or ys[height - 1] - ys[0] != height - 1
        or any(p.x != xs[x] or p.y != ys[y] for y, row in enumerate(points) for x, p in enumerate(row))
    ):
        raise ValueError("The Prefill router requires a rectangular Blackhole worker grid")
    return [*xs, *ys]


def _program(mesh, height, tensors, shift, scale):
    grid = _band(10)
    vision = len(tensors) == 7
    xy = _layout(mesh, height)
    io, compute = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for y in range(10):
        for x in range(12):
            io[x][y] = [x, y]
            if y < height:
                compute[x][y] = [1]

    # Operand CBs, two FP32 projection temporaries, a ranking bias,
    # ranks, scores, two independent selectors and data-movement scratch.
    cbs = [
        *(circular_buffer(grid, i, 160, 2048, ttnn.bfloat16) for i in (0, 1)),
        *(circular_buffer(grid, i, 1, 4096, ttnn.float32) for i in range(2, 7)),
        *(circular_buffer(grid, i, 1, 2048, ttnn.float32) for i in (7, 8)),
        circular_buffer(grid, 9, 1, 8448 if vision else 128, ttnn.uint32),
    ]
    addresses = [t.buffer_address() for t in tensors]
    common = [*addresses[:5], *xy, shift, *addresses[5:]]
    args = [height, scale, *tensor_args(tensors)]

    def dataflow(read):
        flags = [("GATE_LOAD", "1")] if read else []
        if vision:
            flags.append(("GATE_VISION", "1"))
        return ttnn.KernelDescriptor(
            kernel_source=_IO,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            config=ttnn.ReaderConfigDescriptor() if read else ttnn.WriterConfigDescriptor(),
            compile_time_args=args,
            common_runtime_args=common,
            defines=flags,
            runtime_args=io,
        )

    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (2, 3, 4):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    projection = ttnn.KernelDescriptor(
        kernel_source=_PROJECT,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=_band(height),
        compile_time_args=[0, 1, 2, 3, 4, 5, 6, 160, 20, 1, _bits(1), _bits(1), _bits(20), 0],
        runtime_args=compute,
        config=config,
        defines=[("INP_FLOAT32", "1")],
    )
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(7)]
    return ttnn.ProgramDescriptor(kernels=[dataflow(True), dataflow(False), projection], cbs=cbs, semaphores=semaphores)


class PrefillGate:
    """Bind the already packed Verify gate to both SP4 and DP4."""

    def __init__(self, weight, bias, cutoff, scale, vision_delta=None):
        if (
            tuple(weight.shape) != (1, 1, 61440, 32)
            or weight.dtype != ttnn.bfloat16
            or weight.layout != ttnn.TILE_LAYOUT
            or tuple(bias.shape) != (1, 1, 1, 384)
            or bias.dtype != ttnn.float32
            or bias.layout != ttnn.ROW_MAJOR_LAYOUT
            or bias.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or weight.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("Expected the packed EP4 gate and one contiguous FP32 ranking bias")
        self.weight, self.bias, self.vision_delta = weight, bias, vision_delta
        self._shift, self._scale = _bits(cutoff), _bits(scale / router.ROUTED_GAIN)

    def _forward_fused(self, h, grid=None, vl=None):
        n = int(h.shape[2])
        if (
            n not in (32, 160)
            or tuple(h.shape) != (1, 1, n, 5120)
            or h.dtype != ttnn.bfloat16
            or h.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Expected 32 or 160 whole BF16 hidden rows per chip")
        mesh = h.device()

        def out(dtype):
            return ttnn.empty(
                [n, 1, 1, 6],
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        scores, indices = out(ttnn.bfloat16), out(ttnn.uint16)
        tensors = [h, self.weight, self.bias, scores, indices]
        if vl is not None:
            if (
                self.vision_delta is None
                or tuple(vl.shape) != (1, 1, n, 1)
                or vl.layout != ttnn.TILE_LAYOUT
                or vl.dtype != ttnn.float32
            ):
                raise ValueError("Expected one binary FP32 image indicator per Prefill row and a vision bias")
            tensors.extend((vl, self.vision_delta))

        # On a trace miss, reuse the program with fresh buffer addresses.
        # Both processors see the complete list of common arguments.
        if all(t.memory_config() in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG) for t in tensors):
            locations = tuple(t.memory_config() == ttnn.L1_MEMORY_CONFIG for t in tensors)
            key = ("prefill_gate", n, locations, self._shift, self._scale)
            plan = topology(mesh)
            if not plan.replay(key, tensors):
                plan.launch(key, tensors, _program(mesh, n // 32, tensors, self._shift, self._scale), 2 * len(tensors))
        else:
            ttnn.generic_op(tensors, _program(mesh, n // 32, tensors, self._shift, self._scale))
        return scores, indices
