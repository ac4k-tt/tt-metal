# SPDX-License-Identifier: Apache-2.0
"""Small, independent TT-Metal programs for exact-width routed expert work."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from ..ep32_down_return.workspace import workspace

DIR = Path(__file__).resolve().parent
DRAM = ttnn.DRAM_MEMORY_CONFIG
GRID = (11, 10)


def buffer(mesh, shape, dtype, tile=False):
    return ttnn.empty(
        shape, dtype=dtype, layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM
    )


def dispatch(key, tensors, bindings, build):
    """Prepare static per-core arguments once. Patch only the common DRAM address slots."""
    mesh = tensors[0].device()
    plans = workspace(mesh).programs
    if any(t.memory_config() != DRAM for t in tensors):
        ttnn.generic_op(tensors, build())
        return
    # Aliased input slots (for example the final reduction without a
    # routing table) use the original program with its complete IO list.
    if len({t.buffer_address() for t in tensors}) != len(tensors):
        ttnn.generic_op(tensors, build())
        return
    signature = key, tuple((tuple(t.shape), t.dtype, t.layout) for t in tensors)
    program = plans.get(signature)
    if program is None:
        desc = build()
        r, c = tuple(mesh.shape)
        where = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(r - 1, c - 1))
        md = ttnn.MeshProgramDescriptor({where: desc})
        program = ttnn.bringup.prepare_program(md, tensors)
        if program.patch_count != bindings * len(tensors):
            ttnn.generic_op(tensors, md)
            return
        plans[signature] = program
    ttnn.bringup.run_prepared(program, tensors)


def run(
    name, tensors, constants, specs, *, grid=GRID, compute=True, preprocessor=(), fidelity="LoFi", fp32=True, unpack=()
):
    key = (name, tuple(constants), tuple(specs), grid, compute, tuple(preprocessor), fidelity, fp32, tuple(unpack))
    dispatch(
        key,
        tensors,
        3 if compute else 1,
        lambda: _descriptor(name, tensors, constants, specs, grid, compute, preprocessor, fidelity, fp32, unpack),
    )


def _descriptor(name, tensors, constants, specs, grid, compute, preprocessor, fidelity, fp32, unpack):
    x, y = grid
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))])
    args = ttnn.RuntimeArgs()
    for j in range(y):
        for i in range(x):
            args[i][j] = [j * x + i]
    ct = [x * y, *constants, *(a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args())]
    rt = [t.buffer_address() for t in tensors]

    def kernel(kind, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(DIR / (name + "_" + kind + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            config=config,
            compile_time_args=ct,
            runtime_args=args,
            common_runtime_args=rt,
            defines=list(preprocessor),
        )

    kernels = [kernel("read", ttnn.ReaderConfigDescriptor())]
    if compute:
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, fidelity),
            math_approx_mode=False,
            fp32_dest_acc_en=fp32,
            dst_full_sync_en=fp32,
        )
        if unpack:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for idx in unpack:
                modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
        kernels += [kernel("write", ttnn.WriterConfigDescriptor()), kernel("compute", cfg)]
    cbs = [circular_buffer(cores, *spec) for spec in specs]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs)
