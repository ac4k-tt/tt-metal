# SPDX-License-Identifier: Apache-2.0
"""Shared TP8 vocabulary projection. Verify supplies streams. Draft can normalize its final rows in the projection program."""

from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

from .layout import PROJECTION, READOUT
from .readout import Distribution, Readout

ROOT = Path(__file__).resolve().parent
SHARD = 16160


class Head:
    """Verify fuses mHC readout, RMS normalization and projection in one program."""

    def __init__(self, mesh, batch, gamma, weight):
        self.readout = Readout(mesh, batch, gamma, READOUT)
        self.weight = weight
        self.out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.readout.tokens, SHARD]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
        )

    def run(self, x, pre, ctrl):
        kernels, cbs, sems = [], [], []
        inputs = self.readout.append(kernels, cbs, sems, x, pre, ctrl, consumers=PROJECTION)
        return _project(kernels, cbs, sems, inputs, self.weight, self.out, ctrl=ctrl)


class DraftProjection:
    """Project the BF16 MTP norm output directly into Markov's block-major FP32 rows."""

    def __init__(self, mesh, rows, weight):
        if not 1 <= rows <= 32:
            raise ValueError("Draft projection expects one tile row")
        if (
            tuple(weight.shape) != (1, 1, 5120, SHARD)
            or weight.dtype != ttnn.bfloat8_b
            or weight.layout != ttnn.TILE_LAYOUT
            or weight.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("Draft projection requires the model's interleaved BFP8_B TP8 vocabulary shard")
        self.rows, self.weight = rows, weight
        self.distribution = Distribution(mesh, READOUT)
        self.out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, SHARD]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def run(self, xn, *, gamma=None):
        if (
            tuple(xn.shape) != (1, 1, self.rows, 5120)
            or xn.dtype != ttnn.bfloat16
            or xn.layout != ttnn.TILE_LAYOUT
            or xn.memory_config().is_sharded()
        ):
            raise ValueError("Draft projection expects interleaved BF16 tiles [1,1,T,5120]")
        if gamma is not None and (
            tuple(gamma.shape) != (1, 1, 1, 5120) or gamma.dtype != ttnn.bfloat16 or gamma.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Draft RMS expects the model's BF16 norm vector")
        kernels, cbs, sems = [], [], []
        self.distribution.append(kernels, cbs, sems, xn, PROJECTION, draft_gamma=gamma)
        inputs = [xn] if gamma is None else [xn, gamma]
        return _project(kernels, cbs, sems, inputs, self.weight, self.out)


def _project(kernels, cbs, sems, inputs, weight, out, *, ctrl=None):
    """Both paths consume the same eight groups of 20 BF16 tiles on each projection core."""
    workers = _merged_set(PROJECTION)
    cbs += [_cb(workers, 0, 352, 1088, ttnn.bfloat8_b), _cb(workers, 1, 8, 4096, ttnn.float32)]
    rt = ttnn.RuntimeArgs()
    for index, (x, y) in enumerate(PROJECTION):
        rt[x][y] = [index]
    defines = [
        ("LM_H", str(Distribution.h_cb)),
        ("LM_LOGITS", "1"),
        ("LM_GATE", "14"),
        ("LM_H_GROUPS", "8"),
    ]
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)
    rows = int(out.shape[2])
    if ctrl is None:
        # Match the model's 1D TTNN matmul with two K tiles per block and FP32 L1 accumulation.
        partial = 2
        cbs.append(_cb(workers, partial, 4, 4096, ttnn.float32))
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[partial] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.unpack_to_dest_mode = modes
        defines.extend([("LM_DRAFT_ROWS", str(rows)), ("LM_PARTIAL", str(partial))])
        reader_args, sources = _acc(weight), [weight]
    else:
        reader_args, sources = [rows, *_acc(ctrl), *_acc(weight)], [ctrl, weight]

    def add(name, config, args, tensors=()):
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(ROOT / f"{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=workers,
                defines=defines,
                compile_time_args=args,
                runtime_args=rt,
                common_runtime_args=[t.buffer_address() for t in tensors],
                config=config,
            )
        )

    def data_mover(processor, noc):
        return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC)

    add("reader", data_mover(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0), reader_args, sources)
    add("writer", data_mover(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1), _acc(out), [out])
    add("compute", compute, [8, 8, 4])
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    ttnn.generic_op([*inputs, weight, out], program)
    return out
