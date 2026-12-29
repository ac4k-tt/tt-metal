# SPDX-License-Identifier: Apache-2.0
"""Prepare compact RoPE rows in the trace that consumes them."""

from pathlib import Path

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mtp import BLOCK, L_D, NH, NOISE_ID

from ..ops.buffers import circular_buffer


def prepare_rows(state, positions, *, token=None):
    """History uses Verify's indices. Proposal rows expand a single frontier per slot."""
    mesh = positions.device()
    proposal = token is not None
    rows = BLOCK * state.U if proposal else state.T_v
    c, s = state.rope.t["C"], state.rope.t["S"]
    page_bytes = int(positions.buffer_page_size())
    if positions.layout != ttnn.ROW_MAJOR_LAYOUT or positions.dtype != ttnn.int32:
        raise ValueError("Draft positions must be interleaved row-major int32")
    if proposal and (tuple(token.shape) != (state.U, 1) or tuple(positions.shape) != (state.U, 1)):
        raise ValueError("Draft requires one accepted token and frontier per slot")

    def alloc(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)

    out = {key: alloc([1, rows, 1, 512]) for key in ("Ch", "Sh")}
    io = [positions, c, s, *out.values()]
    descriptors = [positions, c, out["Ch"]]
    if proposal:
        out["nSh"] = alloc([1, rows, 1, 512])
        out["mask"] = alloc([rows, 1, NH, L_D])
        tokens = alloc([rows, 1], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        io.extend([state.t["mask"], token, out["nSh"], out["mask"], tokens])
        descriptors.extend([state.t["mask"], token, tokens])

    grid = ttnn.num_cores_to_corerangeset(rows, mesh.compute_with_storage_grid_size(), row_wise=True)
    args = ttnn.RuntimeArgs()
    for row, core in enumerate(ttnn.corerange_to_cores(grid, row_wise=True)):
        args[core.x][core.y] = [row]
    ct = [state.U, page_bytes, NH, L_D, NOISE_ID]
    for tensor in descriptors:
        ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    # Constant prefix tiles, two compact tiles per RoPE tensor, optional
    # six mask tiles, then separately aligned table reads and control words.
    tiles = 2 + 2 * (3 if proposal else 2) + (L_D // 32 if proposal else 0)
    scratch = tiles * 2048 + ((page_bytes + 63) // 64) * 64 + 256 + (2 * L_D + 64 if proposal else 0)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name("inputs.cpp")),
        core_ranges=grid,
        compile_time_args=ct,
        runtime_args=args,
        common_runtime_args=[t.buffer_address() for t in io],
        defines=[("PROPOSAL", "1")] if proposal else [],
        config=ttnn.WriterConfigDescriptor(),
    )
    program = ttnn.ProgramDescriptor(
        kernels=[kernel], cbs=[circular_buffer(grid, 0, 1, scratch, ttnn.bfloat16)], semaphores=[]
    )
    ttnn.generic_op(io, program)
    return (tokens, out) if proposal else out
