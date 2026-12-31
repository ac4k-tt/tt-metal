# SPDX-License-Identifier: Apache-2.0
"""Pack one or two windows per tile with the same FP32 slot sum and BF16 fold."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import ttnn

from ...buffers import circular_buffer

_HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RecordLayout:
    """Describe the logical sources within the existing EP scratch allocation."""

    rows: int = 12
    topk: int = 6
    reader: Path = _HERE / "record_tail.cpp"
    reader_flags: tuple = ()
    writer_flags: tuple = ()


def tail_core_placement(mesh, worker_cores):
    """Freeze a common ordered core list or a complete (mesh row, column) -> ordered cores map."""
    if worker_cores is None:
        return None
    size = mesh.compute_with_storage_grid_size()

    def points(workers):
        cores = tuple(tuple(core) for core in workers)
        if any(len(c) != 2 or not all(isinstance(n, int) for n in c) for c in cores):
            raise ValueError("tail workers require integer (x, y) coordinates")
        if len(set(cores)) != len(cores) or any(not (0 <= x < size.x and 0 <= y < size.y) for x, y in cores):
            raise ValueError("tail worker cores must be distinct and fit the device")
        if len(cores) < 16 or 160 % len(cores):
            raise ValueError("the 160 hidden tiles must divide evenly across at least 16 workers")
        return cores

    if not isinstance(worker_cores, Mapping):
        return points(worker_cores)
    per_chip = {tuple(coord): points(workers) for coord, workers in worker_cores.items()}
    required = {(r, c) for r in range(mesh.shape[0]) for c in range(mesh.shape[1])}
    if (
        len(per_chip) != len(worker_cores)
        or set(per_chip) != required
        or any(not all(isinstance(i, int) for i in coord) for coord in per_chip)
    ):
        raise ValueError("tail placement must cover every mesh coordinate exactly once")
    return per_chip


def build_record_tail(
    slots,
    records,
    shared,
    out,
    *,
    worker_cores=None,
    stream_slots=None,
    stream_writer=None,
    return_fence=None,
    upper_records=None,
    records_layout=RecordLayout(),
    single_slot=False,
):
    """Bind source tiles to the ordered workers per chip. Explicit streaming flags override the L1 16-core default."""
    mesh = slots.device()
    placement = tail_core_placement(mesh, worker_cores)
    if placement is None:
        size = mesh.compute_with_storage_grid_size()
        placement = tail_core_placement(mesh, [(x, y) for y in range(size.y) for x in range(size.x)][:80])
    windows = 1 if upper_records is None else 2
    if slots.shape[1] != 12 * windows:
        raise ValueError("source slots must match the number of return windows")
    rows, topk = records_layout.rows, records_layout.topk
    # Keep the mailbox stride at 12. Only the tilize, MAC, fold and
    # transfer pages shrink for a single contiguous six-position slot.
    if single_slot and (windows != 1 or rows != 12):
        raise ValueError("single-slot packing requires a single 12-row return mailbox")
    tile_bytes = 512 if single_slot else windows * ((rows + 15) // 16) * 1024
    sharded = slots.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    if return_fence is not None and not sharded:
        raise ValueError("receiver completion must be bound to source L1 slot pages")
    l1_shards = None
    if sharded:
        from ..moe_return import _source_slot_shards, source_slot_endpoints

        l1_shards = _source_slot_shards(slots.memory_config(), 12 * windows)
        if l1_shards is None:
            raise ValueError("expected eight 9-row or 72 1-row source slot shards")

    dim = ttnn.TileDescriptor(tile_bytes // 64, 32)
    reader_args = [v for t in (slots, shared) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    out_args = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    logical_drain = ttnn.corerange_to_cores(records.memory_config().shard_spec.grid, row_wise=True)[0]

    @lru_cache(maxsize=None)
    def layout(points):
        cores = [ttnn.CoreCoord(x, y) for x, y in points]
        auto_stream = sharded and len(points) in (16, 32)
        stream_reads = auto_stream if stream_slots is None else stream_slots
        stream_writes = auto_stream if stream_writer is None else stream_writer
        tpc = 160 // len(cores)
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in cores})
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c.x][c.y] = [i * tpc]

        def tiles(index, pages):
            return ttnn.CBDescriptor(
                total_size=tile_bytes * pages,
                core_ranges=grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=index, data_format=ttnn.bfloat16, page_size=tile_bytes, tile=dim
                    )
                ],
            )

        def kernel(path, ct, common, cfg, *, compute=False):
            return ttnn.KernelDescriptor(
                kernel_source=str(path),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid,
                compile_time_args=ct,
                common_runtime_args=common,
                runtime_args=ttnn.RuntimeArgs() if compute else rt,
                config=cfg,
                defines=[("TAIL_FOLD", "1"), ("CB_MID", "6"), ("CB_FOLD", "5")] if compute else [],
            )

        def make_reader(record_drain, extra=()):
            reader = kernel(
                records_layout.reader,
                [tpc, *reader_args],
                [
                    slots.buffer_address(),
                    shared.buffer_address(),
                    records.buffer_address(),
                    record_drain.x,
                    record_drain.y,
                    *extra,
                    *(return_fence or ()),
                ],
                ttnn.ReaderConfigDescriptor(),
            )
            flags = [("SOURCE_SLOT_L1", "1")] if extra else []
            if extra and len(extra) != 8:
                flags.extend(
                    [
                        ("SOURCE_SLOT_SHARDS", str(len(extra))),
                        ("SOURCE_SLOT_ROWS", str(windows * 72 // len(extra))),
                    ]
                )
            if stream_reads:
                flags.append(("STREAM_SOURCE_SLOTS", "1"))
            if return_fence is not None:
                flags.append(("WAIT_FOR_SOURCE_RETURN", "1"))
            if upper_records is not None:
                args = list(reader.common_runtime_args)
                flags.append(("SECOND_RECORD_ARG", str(len(args))))
                reader.common_runtime_args = [*args, upper_records.buffer_address()]
            reader.defines = [*flags, *records_layout.reader_flags]
            return reader

        writer = kernel(
            _HERE / "record_tail_writer.cpp", [tpc, *out_args], [out.buffer_address()], ttnn.WriterConfigDescriptor()
        )
        if stream_writes:
            writer.defines = [("STREAM_Y_WRITES", "1")]
        if upper_records is not None:
            writer.defines = [*writer.defines, ("TWO_WINDOWS", "1")]
        if records_layout.writer_flags:
            writer.defines = [*writer.defines, *records_layout.writer_flags]
        compute = kernel(
            _HERE.parent / "record_tail_compute.cpp",
            [tpc, topk, 0, 1, 16, 4],
            [],
            ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
            compute=True,
        )
        cbs = [
            tiles(0, topk * tpc),
            tiles(1, topk),
            circular_buffer(grid, 2, 1, windows * rows * 32, ttnn.uint32),
            circular_buffer(grid, 3, 1, 1024, ttnn.uint32),
            tiles(4, topk * tpc),
            tiles(5, tpc),
            tiles(6, tpc),
            tiles(16, tpc),
        ]

        def program(record_drain, endpoints=()):
            return ttnn.ProgramDescriptor(
                kernels=[make_reader(record_drain, endpoints), writer, compute], cbs=cbs, semaphores=[]
            )

        return program

    per_chip = isinstance(placement, dict)
    if not (per_chip or sharded):
        return layout(placement)(mesh.worker_core_from_logical_core(logical_drain))

    programs = ttnn.MeshProgramDescriptor()
    for r in range(mesh.shape[0]):
        for c in range(mesh.shape[1]):
            coord = ttnn.MeshCoordinate(r, c)
            drain = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core(mesh, coord, logical_drain)
            endpoints = source_slot_endpoints(mesh, coord, l1_shards) if sharded else ()
            program = layout(placement[(r, c)] if per_chip else placement)
            programs[ttnn.MeshCoordinateRange(coord, coord)] = program(drain, endpoints)
    return programs
