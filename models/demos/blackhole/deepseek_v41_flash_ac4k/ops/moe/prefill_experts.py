# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-program EP4 prefill on the decode weights for a 5120 x 288 expert shard."""

import os
from pathlib import Path

import ttnn

from ..buffers import circular_buffer
from .ep4_splitk_weights import DOWN_PAGES, GATE_PAGES, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TILE

_KERNELS = Path(__file__).resolve().with_name("prefill_kernels")
_COMPUTE = (
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/"
    "unified_routed_expert_ffn/device/kernels/compute/fused_swiglu.cpp"
)
_GRID_X = 8
_GLOBAL_EXPERTS = 4 * LOCAL_EXPERTS


def _acc(tensor):
    return ttnn.TensorAccessorArgs(tensor).get_compile_time_args()


def _validate_weights(gate_up, down, splitk_down4):
    splitk = len(gate_up.shape) == 4
    if splitk:
        shapes = [(1, 1, LOCAL_EXPERTS * pages * TILE, TILE) for pages in (GATE_PAGES, DOWN_PAGES)]
        memory_layout = ttnn.TensorMemoryLayout.INTERLEAVED
        dtypes = (ttnn.bfloat4_b,)
    else:
        if splitk_down4:
            raise ValueError("Down4 requires compact split-K weights")
        shapes = [(8, 1, LOCAL_EXPERTS, 14, 224, 128), (8, 1, LOCAL_EXPERTS, 5, 448, 128)]
        memory_layout = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        dtypes = (ttnn.bfloat4_b, ttnn.bfloat8_b)
    for tensor, shape in zip((gate_up, down), shapes):
        memory = tensor.memory_config()
        if (
            tuple(tensor.shape) != shape
            or tensor.layout != ttnn.TILE_LAYOUT
            or tensor.dtype not in dtypes
            or tensor.dtype != gate_up.dtype
            or memory.buffer_type != ttnn.BufferType.DRAM
            or memory.memory_layout != memory_layout
        ):
            raise ValueError(f"EP4 prefill expected a packed tiled weight table of shape {shape} in {memory_layout}")
    return splitk


def _runtime_args(mesh, grid_y, groups=1):
    # Each worker row exchanges activations horizontally. The diagonal senders
    # read both projections and multicast them vertically to the other rows.
    reader, writer, compute = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    xy = {}
    for y in range(grid_y * groups):
        for x in range(_GRID_X):
            worker = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            xy[x, y] = (worker.x, worker.y)
    for y in range(grid_y * groups):
        group, local_y = divmod(y, grid_y)
        first = group * grid_y
        last = first + grid_y - 1
        bounds = [*xy[0, first], *xy[_GRID_X - 1, last]]
        row = [v for x in range(_GRID_X) for v in xy[x, y]]
        for x in range(_GRID_X):
            sender_y = x % grid_y
            column = [local_y, x, int(local_y == sender_y), *xy[x, first], *xy[x, last]]
            writer[x][y] = column
            args = [*column, *xy[x, first + sender_y], *bounds, *row]
            if groups > 1:
                args.append(group)
            reader[x][y] = args
            # Nine Gate/Up tiles require five columns of width two. Down
            # uses all eight columns with four subblocks of width five.
            compute[x][y] = [int(2 * x < INTERMEDIATE // TILE), 4, x, _GRID_X, local_y]
    return reader, writer, compute


def _buffers(cores, weight_dtype):
    bf16, bf8 = ttnn.bfloat16, ttnn.bfloat8_b
    weight_bytes = 576 if weight_dtype == ttnn.bfloat4_b else 1088
    # The stock compute kernel consumes a full 4-row block even for short
    # experts. Input, weights and output have two slots for overlapping I/O.
    specs = [
        ("cb_in0_x", 0, 128, 1088, bf8),
        ("cb_x_rm", 16, 64, 2048, bf16),
        ("cb_x_tilized", 20, 64, 1088, bf8),
        ("cb_in1_gate", 1, 64, weight_bytes, weight_dtype),
        ("cb_in1_up", 2, 64, weight_bytes, weight_dtype),
        ("cb_in1_down", 3, 80, weight_bytes, weight_dtype),
        ("cb_gate_intermed", 4, 8, 1088, bf8),
        ("cb_activated", 6, 8, 1088, bf8),
        ("cb_mm_partials_gu", 7, 8, 2048, bf16),
        ("cb_mm_partials_up", 13, 8, 2048, bf16),
        ("cb_mm_partials_d", 8, 80, 2048, bf16),
        ("cb_out", 9, 10, 1088, bf8),
        ("cb_in0_down_full", 12, 16, 1088, bf8),
        ("cb_counts_scratch", 10, 1, 4 * _GLOBAL_EXPERTS, ttnn.uint32),
        ("cb_idx_scratch", 11, 1, 4 * LOCAL_EXPERTS, ttnn.uint32),
        ("cb_start_scratch", 15, 1, 4 * _GLOBAL_EXPERTS, ttnn.uint32),
    ]
    cbs = [circular_buffer(cores, index, pages, size, dtype) for _, index, pages, size, dtype in specs]
    # cb_up_intermed is a required name, unused by fused Gate/Up.
    names = [(name, index) for name, index, *_ in specs] + [("cb_up_intermed", 5)]
    return cbs, names


def _compute_args(chunk_tiles, num_chunks):
    # v0.28.2 fused_swiglu.cpp accepts an eight-word matmul description
    # per projection. Gate and Up share the activation K block of 16 tiles.
    gate_up = [16, 4, 64, 16, 1, 32, 2, 10]
    down = [2, 4, 8, 2, 4, 40, 20, 8]
    subblocks = [1, 2, 8, 1, 5, 5, 80]
    schedule = [num_chunks, LOCAL_EXPERTS, chunk_tiles, 1, INTERMEDIATE // TILE, 0, 0xFFFFFFFF]
    return [*gate_up, *gate_up, *down, *subblocks, *schedule]


def ep4_routed_experts(
    x,
    offsets,
    counts,
    global_ids,
    gate_up,
    down,
    *,
    max_dispatched_tokens_per_expert,
    compute_kernel_config,
    splitk_down4=False,
    expert_groups=1,
):
    """Use device counts and region offsets to process all nonempty experts in one dispatch."""
    mesh = x.device()
    tensors = [x, counts, global_ids, offsets, gate_up, down]
    if any(not ttnn.is_tensor_storage_on_device(t) or not t.is_allocated() or t.device() != mesh for t in tensors):
        raise ValueError("EP4 prefill requires all inputs on the same device")
    if expert_groups not in (1, 2, 4):
        raise ValueError("EP4 prefill supports one, two or four expert groups")
    # The compute kernel uses a group-local height. Buffer allocations and
    # semaphore IDs cover all workers of the single device program.
    grid_y = 8 // expert_groups if expert_groups > 1 else int(os.environ.get("DSV41_RING_GRID_Y", "8"))
    height = grid_y * expert_groups
    grid = mesh.compute_with_storage_grid_size()
    if (
        mesh.arch() != ttnn.device.Arch.BLACKHOLE
        or mesh.dram_grid_size().x != 8
        or grid.x < _GRID_X
        or grid_y < 2
        or height > grid.y
    ):
        raise ValueError(f"EP4 prefill needs a Blackhole with eight DRAM banks and an 8 x {height} worker grid")
    cfg = compute_kernel_config
    if cfg.math_fidelity != ttnn.MathFidelity.LoFi or cfg.fp32_dest_acc_en or cfg.math_approx_mode:
        raise ValueError("EP4 prefill uses LoFi with bf16 destination and exact SFPU")
    if (
        len(x.shape) != 2
        or x.shape[-1] != HIDDEN
        or x.shape[-2] % TILE
        or x.layout != ttnn.ROW_MAJOR_LAYOUT
        or x.dtype != ttnn.bfloat16
        or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        or not 0 < max_dispatched_tokens_per_expert <= x.shape[-2]
    ):
        raise ValueError("EP4 prefill requires a tile-aligned [M, 5120] row-major bf16 dispatch buffer in DRAM")
    for tensor, size in ((offsets, _GLOBAL_EXPERTS), (counts, _GLOBAL_EXPERTS), (global_ids, LOCAL_EXPERTS)):
        if (
            tuple(tensor.shape) not in ((size,), (1, size))
            or tensor.dtype != ttnn.uint32
            or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
            or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError(f"EP4 prefill requires {size} row-major uint32 metadata entries in DRAM")
    splitk = _validate_weights(gate_up, down, splitk_down4)
    out = ttnn.empty(
        x.shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(_GRID_X - 1, height - 1))])
    reader, writer, compute = _runtime_args(mesh, grid_y, expert_groups)
    cbs, named = _buffers(cores, gate_up.dtype)
    m_tiles = (max_dispatched_tokens_per_expert + TILE - 1) // TILE
    chunk_tiles = 4 * grid_y
    min_chunk = min(16, chunk_tiles)
    num_chunks = (m_tiles + min_chunk - 1) // min_chunk
    named.extend(
        [
            ("m_tiles_full", m_tiles),
            ("dst_m_tiles", x.shape[-2] // TILE),
            ("num_chunks_max", num_chunks),
            ("writer_mcasts_in1", int("DS_NO_WRITER_MCAST" not in os.environ)),
        ]
    )
    weight_flags = []
    if splitk:
        weight_flags.append(("SPLITK_EP4_WEIGHTS", "1"))
    if splitk_down4:
        weight_flags.append(("SPLITK_EP4_DOWN4", "1"))
    reader_flags = weight_flags.copy()
    if expert_groups > 1:
        reader_flags.append(("EP4_EXPERT_GROUPS", str(expert_groups)))

    def kernel(source, config, runtime, compile_args, common=(), flags=()):
        return ttnn.KernelDescriptor(
            kernel_source=str(source),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=compile_args,
            named_compile_time_args=named,
            defines=[("ADAPT_GRID_Y", str(grid_y)), *flags],
            runtime_args=runtime,
            common_runtime_args=[t.buffer_address() for t in common],
            config=config,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                _KERNELS / "reader.cpp",
                ttnn.ReaderConfigDescriptor(),
                reader,
                [*_acc(x), *_acc(gate_up), *_acc(down), *_acc(counts), *_acc(global_ids), *_acc(offsets)],
                tensors,
                flags=reader_flags,
            ),
            kernel(
                _KERNELS / "writer.cpp",
                ttnn.WriterConfigDescriptor(),
                writer,
                [*_acc(out), *_acc(gate_up), *_acc(down)],
                [out, gate_up, down],
                flags=weight_flags,
            ),
            kernel(
                _COMPUTE,
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    fp32_dest_acc_en=False,
                    dst_full_sync_en=False,
                    math_approx_mode=False,
                ),
                compute,
                _compute_args(chunk_tiles, num_chunks),
                flags=[("PACKER_L1_ACC", "1"), ("FP32_DEST_ACC_EN", "0"), ("CLAMPED_SILU_GLU", "1")],
            ),
        ],
        cbs=cbs,
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(13)],
    )
    ttnn.generic_op([*tensors, out], program)
    return out
