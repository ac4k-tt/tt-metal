# SPDX-License-Identifier: Apache-2.0
"""Expand reduced expert contributions into the four residual streams."""

from pathlib import Path

import ttnn

from ...config import residual_rows

ROOT = Path(__file__).resolve().parent


def build(x, y, comb, post, pre, ctrl, out, *, collapse=False):
    """Expand four residual streams, optionally collapsing the final Draft layer to BF16."""
    tokens = int(ctrl.shape[0])
    if tokens not in (6, 12, 24):
        raise ValueError("FFNPost expects 6, 12 or 24 rows")
    rows = residual_rows(tokens)
    packed = tuple(x.shape) == (1, 1, 4 * rows, 5120)
    x_shape = (1, 1, 4 * rows, 5120) if packed else (rows, 1, 4, 5120)
    if collapse and not packed:
        raise ValueError("the final Draft collapse requires packed rows")
    output_width = 5120 if collapse else 20480
    spec = [
        (x, x_shape),
        (y, (1, 1, tokens, 5120)),
        (comb, (rows, 1, 4, 4)),
        (post, (rows, 1, 4, 1)),
        (pre, (rows, 1, 1, 4)),
        (out, (1, 1, rows, output_width)),
    ]
    for t, shape in spec:
        assert tuple(t.shape) == shape and t.layout == ttnn.TILE_LAYOUT
        assert t.dtype == (ttnn.bfloat16 if t is y or (t is out and collapse) else ttnn.float32)
        if t is y or t is out or (t is x and packed):
            assert t.memory_config() in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
        else:
            assert t.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert tuple(ctrl.shape) == (tokens, 32) and ctrl.dtype == ttnn.int32 and (ctrl.layout == ttnn.ROW_MAJOR_LAYOUT)
    assert ctrl.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert all(t.buffer_address() != out.buffer_address() for t in (x, y, comb, post, pre, ctrl))
    grid = x.device().compute_with_storage_grid_size()
    assert grid.x >= 12 and grid.y >= 8

    def rectangle(start, end):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, start), ttnn.CoreCoord(11, end))])

    cores = rectangle(0, 7)
    tiles = 5 if rows == 12 else 10
    runtimes = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
    for rank in range(96):
        cy, cx = divmod(rank, 12)
        side = cy // 4
        bank = cy % 4 + 4 * (cx // 6 ^ side)
        lane = side * 6 + cx % 6
        group, column = divmod(lane, 20 // tiles)
        rotation = rank // 2 % tiles
        args = [4 * group, bank + 8 * column * tiles, rotation]
        runtimes[side][cx][cy] = args

    def cb(index, count):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)
        return ttnn.CBDescriptor(total_size=count * 4096, core_ranges=cores, format_descriptors=[fmt])

    cbs = [cb(0, 1), cb(1, tiles), cb(2, tiles), cb(3, 1), cb(4, 1)]
    if collapse:
        from ..buffers import circular_buffer

        cbs.extend([cb(5, 1), circular_buffer(cores, 6, tiles, 2048, ttnn.bfloat16)])
    # Policy 6 addresses each stream via its own interleaved L1 page.
    # The DRAM writer can reuse the same bank across all four streams.
    policy = 6 if out.memory_config() == ttnn.L1_MEMORY_CONFIG else 1

    def kernel(name, config, tensors, region, rt):
        params = [tiles, 1, 0, 7 if name == "reader" and packed else policy, 2]
        args = [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        return ttnn.KernelDescriptor(
            kernel_source=str(ROOT / (name + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=region,
            compile_time_args=params + args,
            runtime_args=rt,
            common_runtime_args=[t.buffer_address() for t in tensors],
            config=config,
        )

    writer_name = "final_writer" if collapse else "writer"
    compute_name = "final_compute" if collapse else "compute"
    inputs = [comb, post, ctrl, pre, out] if collapse else [comb, post, ctrl, out]
    kernels = []
    noc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    for side, rt in enumerate(runtimes):
        region = rectangle(4 * side, 4 * side + 3)
        reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc[side])
        writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc[1 - side])
        kernels.append(kernel("reader", reader, [x, y], region, rt))
        kernels.append(kernel(writer_name, writer, inputs, region, rt))
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    kernels.append(kernel(compute_name, compute, [], cores, ttnn.RuntimeArgs()))
    semaphores = []
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)

    def invoke():
        ttnn.generic_op([x, y, *inputs], program)
        return (out, pre)

    return invoke
