# SPDX-License-Identifier: Apache-2.0
"""Native 12-row Blackhole router stage for the DeepSeek V4.1 Flash EP4 operator.

Uses a 24-projection / 12-reducer program. Every chip reads its own X and
the replicated gate from interleaved DRAM. Each
row of the uint16 L1 result contains the six global expert IDs in order (0:6)
and their six BF16 weight bit patterns (8:14). Words 6, 7, 14 and 15 are zero.
The output is local to the dispatch worker (0,8) on each participating chip.
"""

from pathlib import Path

import torch

import ttnn

_KERNELS = Path(__file__).resolve().with_name("router_records_kernels")
_ROWS = 12
_PROJECTION = (3, 0, 10, 2)
_REDUCERS = (3, 3, 8, 4)
_DISPATCH = (0, 8, 0, 8)
_READY = 2
_WEIGHT_READY = 4


def pack_router_weight(weight):
    """Pack logical BF16 [hidden, experts] for 8 interleaved Blackhole DRAM banks."""
    if tuple(weight.shape) != (5120, 384) or weight.dtype != torch.bfloat16:
        raise ValueError("router weight must have shape [5120,384] and dtype BF16")
    # A page is one [32,32] tile. For a fixed expert panel and K tile,
    # consecutive pages select the eight independent physical K stripes.
    return weight.reshape(8, 20, 32, 12, 32).permute(3, 1, 0, 2, 4).reshape(1, 1, 61440, 32).contiguous()


def prepare_router_weight(mesh, weight):
    """Upload the replicated, packed gate once when loading model weights."""
    return ttnn.from_torch(
        pack_router_weight(weight),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _cores(*rectangles):
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, y0, x1, y1 in rectangles}
    )


def _record_memory_config():
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_cores(_DISPATCH), [_ROWS, 16], ttnn.ShardOrientation.ROW_MAJOR),
    )


def allocate_router_records(mesh):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([_ROWS, 16]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, _record_memory_config()
    )


def _validate_tensor(name, tensor, shape, dtype, layout, memory, mesh):
    if (tuple(tensor.shape), tensor.dtype, tensor.layout) != (shape, dtype, layout):
        raise ValueError(f"{name} must have shape {shape}, dtype {dtype} and layout {layout}")
    if not ttnn.is_tensor_storage_on_device(tensor) or not tensor.is_allocated():
        raise ValueError(f"{name} must be an allocated device tensor")
    if tensor.device() != mesh or tensor.memory_config() != memory:
        raise ValueError(f"{name} must be on the same mesh with the required memory configuration")


def build_router_records(x, packed_weight, ranking_bias, records, *, worker_placement=None):
    """Build a composable program for already allocated chip-local inputs and output.

    Ready semaphore 2 on worker (0,8) receives bit r after all 32 bytes of row r
    have arrived. A consumer fused into this program can wait on these bits.
    worker_placement uses the same whole-program mapping as build_ep4_router.
    """
    if records is None:
        raise ValueError("an allocated router record tensor is required")
    return _build_router(x, packed_weight, ranking_bias, records, worker_placement)


def build_ep4_router(x, packed_weight, ranking_bias, *, worker_placement=None, source_rows=None, paired=False):
    """Build the native Router for two chip-local EP4 Fabric senders.

    CB15 holds twelve 32-byte L1 records per window. (0,8) receives
    every row, (1,8) receives odd rows. The writing Q sets semaphore 2 bit r
    on each recipient only after its row bytes arrive. Reserve this descriptor's
    first CB before other role-specific buffers when composing the EP4 program.

    A fused expert program may supply a complete worker_placement mapping from
    canonical (x,y) worker coordinates to distinct physical-layout logical
    workers. Keys cover the 8x3 rectangle starting at (3,0) (projection) and
    the 6x2 rectangle starting at (3,3) (reduction). The dispatch workers
    (0,8) and (1,8) stay fixed, on each chip. This also relocates every internal
    NoC endpoint, circular buffer and semaphore to the same worker mapping.
    In paired mode two disjoint 36-core routers target separate halves of
    one dispatch mailbox on the same pair of Fabric endpoints.
    """
    return _build_router(x, packed_weight, ranking_bias, None, worker_placement, source_rows, paired)


def _build_router(x, packed_weight, ranking_bias, records, worker_placement, source_rows=None, paired=False):
    if not ttnn.is_tensor_storage_on_device(x):
        raise ValueError("x must be a Blackhole device tensor")
    mesh = x.device()
    grid = mesh.compute_with_storage_grid_size()
    if mesh.arch() != ttnn.device.Arch.BLACKHOLE or grid.x < 11 or grid.y < 9 or mesh.dram_grid_size().x != 8:
        raise ValueError("router requires an eight-bank Blackhole with an 11x9 or larger worker grid")
    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = _ROWS if source_rows is None else source_rows
    if paired and (rows != 24 or records is not None or worker_placement is not None or grid.y < 10):
        raise ValueError("paired dispatch needs a 24-row input and two disjoint five-row router grids")
    if rows not in (6, 12, 24):
        raise ValueError("Verify router needs one, two or four source slots")
    _validate_tensor("x", x, (rows, 1, 1, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dram, mesh)
    _validate_tensor("packed_weight", packed_weight, (1, 1, 61440, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, dram, mesh)
    _validate_tensor("ranking_bias", ranking_bias, (1, 1, 1, 384), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dram, mesh)
    tensor_result = records is not None
    if tensor_result:
        _validate_tensor(
            "records", records, (_ROWS, 16), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, _record_memory_config(), mesh
        )

    def points(rectangles):
        return [(x, y) for x0, y0, x1, y1 in rectangles for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

    sources = points((_PROJECTION, _REDUCERS))
    if worker_placement is None:
        placement = {}
    else:
        placement = dict(worker_placement)
        if set(placement) != set(sources):
            raise ValueError("router placement must specify all 24 projection and 12 reduction workers")
        sites = set(placement.values())
        if len(sites) != len(sources) or sites & {(0, 8), (1, 8)}:
            raise ValueError("router workers and Fabric dispatch workers must be distinct")
        if any(not (0 <= x < grid.x and 0 <= y < grid.y) for x, y in sites):
            raise ValueError("router placement is outside the worker grid")

    def site(x, y):
        return placement.get((x, y), (x, y))

    def placed_cores(*rectangles):
        if not placement:
            return _cores(*rectangles)
        located = [ttnn.CoreCoord(*site(x, y)) for x, y in points(rectangles)]
        return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in located])

    def xy(x, y):
        point = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*site(x, y)))
        return [point.x, point.y]

    def math_config():
        return ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    reduce_math = math_config()
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[4] = unpack[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
    reduce_math.unpack_to_dest_mode = unpack
    reader, writer = ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()
    tail_chunk = 5 if source_rows is not None else 8
    # R/Q occupy y=0..4 and y=5..9. The two dispatch workers stay at y=8.
    def shifted(rectangle, wave):
        x0, y0, x1, y1 = rectangle
        return x0, y0 + wave * 5, x1, y1 + wave * 5

    def router_kernels(wave):
        shift = wave * 5
        projection = placed_cores(shifted(_PROJECTION, wave))
        reducers = placed_cores(shifted(_REDUCERS, wave))
        q_xy = [v for i in range(_ROWS) for v in xy(3 + i % 6, 3 + shift + i // 6)]
        r_xy = [v for i in range(24) for v in xy(3 + i % 8, shift + i // 8)]
        r_args, q_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for bank in range(8):
            for group in range(3):
                sender = 0 if source_rows is None else group
                peers = [v for other in range(3) if other != sender for v in xy(3 + bank, shift + other)]
                rx, ry = site(3 + bank, shift + group)
                r_args[rx][ry] = [
                    bank,
                    group,
                    x.buffer_address(),
                    packed_weight.buffer_address(),
                    *q_xy,
                    *peers,
                    bank,
                ]
                if paired:
                    # Match the other window's worker with the same DRAM bank and expert columns.
                    r_args[rx][ry].extend(xy(3 + bank, (1 - wave) * 5 + group))
        for i in range(_ROWS):
            stripe = i % 3
            scan = q_xy if stripe == 2 else r_xy[stripe * 24 : (stripe + 1) * 24]
            # The fixed destination and ready bit only depend on the row, never on its route.
            output_address = [records.buffer_address() + i * 32] if tensor_result else []
            qx, qy = site(3 + i % 6, 3 + shift + i // 6)
            q_args[qx][qy] = [
                i,
                ranking_bias.buffer_address(),
                *xy(0, 8),
                *q_xy,
                *scan,
                *output_address,
                1 << (wave * _ROWS + i),
            ]

        def kernel(name, cores, args, config, defines=()):
            if paired and name == "r_reader":
                defines = [*defines, ("ROUTER_WEIGHT_READY", _WEIGHT_READY)]
            if wave:
                defines = [*defines, ("MOE_WINDOW_INDEX", wave)]
            return ttnn.KernelDescriptor(
                kernel_source=str(_KERNELS / f"router_{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=[_ROWS, _READY],
                runtime_args=args,
                config=config,
                defines=[(key, str(value)) for key, value in defines],
            )

        return [
            kernel("r_reader", projection, r_args, reader, [("ROUTER_R_TAIL_CHUNK_TILES", tail_chunk)]),
            kernel("r_compute", projection, r_args, math_config(), [("ROUTER_R_TAIL_CHUNK_TILES", tail_chunk)]),
            kernel("r_writer", projection, r_args, writer),
            kernel("reduce_reader", reducers, q_args, reader),
            kernel("reduce_compute", reducers, q_args, reduce_math, [("INP_FLOAT32", 1)]),
            kernel(
                "reduce_writer",
                reducers,
                q_args,
                writer,
                [] if tensor_result else list(zip(("ROUTER_PAIR_D1_X", "ROUTER_PAIR_D1_Y"), xy(1, 8))),
            ),
        ]

    waves = range(2 if paired else 1)
    kernels = [kernel for wave in waves for kernel in router_kernels(wave)]
    r_regions = [shifted(_PROJECTION, wave) for wave in waves]
    q_regions = [shifted(_REDUCERS, wave) for wave in waves]
    projection, reducers = placed_cores(*r_regions), placed_cores(*q_regions)
    workers = placed_cores(*r_regions, *q_regions)

    def cb(cores, index, pages, size, dtype, tile=None):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size, tile=tile)
        return ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt])

    # Shared buffers must be allocated before role-specific buffers. R accesses
    # the corresponding Q buffer at the same local address through the NoC.
    half = ttnn.TileDescriptor(16, 32)
    bf, fp = ttnn.bfloat16, ttnn.float32
    buffers = [
        cb(workers, 4, 8, 4096, fp),
        *(cb(workers, i, 1, 4096, fp) for i in (6, 7, 8)),
        cb(projection, 0, 20, 1024, bf, half),
        # A peer can write its last panel before this R has consumed the first one.
        cb(projection, 1, 80 if paired else 40, 2048, bf),
        cb(projection, 2, 2, 2048, fp, half),
        cb(projection, 3, 20, 1024, bf, half),
        cb(reducers, 5, 1, 4096, fp),
    ]
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=workers, initial_value=0) for i in (0, 1, 3)]
    if paired:
        semaphores.append(ttnn.SemaphoreDescriptor(id=_WEIGHT_READY, core_ranges=projection, initial_value=0))
    destinations = _DISPATCH if tensor_result else (0, 8, 1, 8)
    if not tensor_result:
        mailbox = placed_cores(*r_regions, *q_regions, destinations)
        buffers.insert(0, cb(mailbox, 15, len(waves) * _ROWS, 32, ttnn.uint16))
    semaphores.append(ttnn.SemaphoreDescriptor(id=_READY, core_ranges=_cores(destinations), initial_value=0))
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores)


def router_records(x, packed_weight, ranking_bias, *, output=None):
    """Compute 12 local L1 route records, optionally overwriting a persistent output."""
    records = allocate_router_records(x.device()) if output is None else output
    program = build_router_records(x, packed_weight, ranking_bias, records)
    ttnn.generic_op([x, packed_weight, ranking_bias, records], program)
    return records
