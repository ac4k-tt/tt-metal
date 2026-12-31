# SPDX-License-Identifier: Apache-2.0
"""EP32 stable expert ordering shared by Gate/Up and the fused Down consumer."""

from dataclasses import dataclass, field
from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from ..prefill_mesh.mesh_scatter import pack, tensor_args
from .workspace import workspace

KERNELS = Path(__file__).with_name("kernels")
DRAM = ttnn.DRAM_MEMORY_CONFIG
UINT = ttnn.uint32
ORIGINS = 32
GROUP_CORES = 18
PORTS = 8


@dataclass(frozen=True)
class DownReturnConfig:
    """Tunable resource split for one 8 by 4 Blackhole Galaxy.

    batch_rows bounds the number of origin rows in one internal Down block.
    A skewed route can end a block earlier. ready_tiles controls how many
    complete 32-row tiles of Down release the next weighted groups.

    dense_experts packs Gate/Up once per expert. Unconsumed FP32 rows
    cross batch boundaries inside the same program. Matrix tiles are
    always 32 rows. With 40 stored rows per worker, batch_rows above
    256 selects a rolling window of 96 tiles over 120 physical tiles.
    The first 24 tiles can be written while the previous window drains.
    At most 512 positions per origin are considered in this mode.

    dynamic_reduction chooses the final FP32 reduction site on device.
    It preserves the choice order, then sends only the final BF16 row
    to the request owner. It requires whole-expert ordering, as does
    more than 32 stored rows per core. Both enable that layout automatically.

    balance_reduction_slots adds a small load penalty when choosing
    a dynamic reduction site. The default preserves the original site
    assignment. The same placement must feed Gate/Up and Down.

    Down blocks stay in L1 until their local readers retire them.
    All weighted FP32 contributions use the same DRAM inbox layout.
    """

    down_lanes: int = 3
    reducers: int = 10
    batch_rows: int = 256
    ready_tiles: int = 1
    split_banks: bool = True
    dense_experts: bool = False
    dynamic_reduction: bool = False
    down_rows_per_core: int = 32
    balance_reduction_slots: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if self.down_lanes not in (2, 3, 4) or not 4 <= self.reducers <= 16 or not 72 <= self.cores <= 120:
            raise ValueError("Expected 2 to 4 Down lanes and 4 to 16 reducers on 72 to 120 workers")
        if type(self.batch_rows) is not int or not 8 <= self.batch_rows <= 512 or self.batch_rows % 8:
            raise ValueError("batch_rows must be a multiple of 8 in [8, 512]")
        if not isinstance(self.dynamic_reduction, bool) or not isinstance(self.balance_reduction_slots, bool):
            raise TypeError("dynamic_reduction and balance_reduction_slots must be boolean")
        if self.balance_reduction_slots and not self.dynamic_reduction:
            raise ValueError("Slot balancing requires dynamic_reduction")
        if type(self.down_rows_per_core) is not int or self.down_rows_per_core not in (32, 34, 36, 38, 40):
            raise ValueError("down_rows_per_core must be an even number from 32 to 40")
        if (self.dynamic_reduction or self.down_rows_per_core > 32) and (
            self.down_lanes,
            self.reducers,
        ) != (3, 10):
            raise ValueError("Dynamic reduction and extended row storage require the 96-core split")
        if self.dense_layout and self.bank < 48:
            raise ValueError("Dense expert placement requires at least 48 slots per L1 bank")
        if type(self.ready_tiles) is not int or not 1 <= self.ready_tiles <= self.bank:
            raise ValueError("A release must fit in one L1 bank")
        if self.rolling_layout:
            if self.down_rows_per_core != 40:
                raise ValueError("Batches above 256 positions need 40 stored rows")
            if 24 % self.ready_tiles:
                raise ValueError("ready_tiles must divide the 24 independent rolling tiles")

    @property
    def rolling_layout(self):
        return self.batch_rows > 256

    @property
    def dense_layout(self):
        return self.dense_experts or self.dynamic_reduction or self.down_rows_per_core > 32

    @property
    def cores(self):
        return 20 * self.down_lanes + PORTS + GROUP_CORES + self.reducers

    @property
    def bank(self):
        if self.rolling_layout:
            return 96
        # Every two extra rows per worker contribute three complete
        # 32-row blocks to each bank of 48 workers.
        return (self.cores // 2) * self.down_rows_per_core // 32

    @property
    def unit(self):
        if self.dense_layout:
            return 2
        # All 32 origins may select six slots here. Rounding up 13
        # histograms costs at most 12 extra tiles per unit.
        return 8 if self.bank == 60 else 4


@dataclass(frozen=True)
class ExpertPlacement:
    """Gate/Up consumes ends and indices. Down uses schedule and groups."""

    ends: ttnn.Tensor
    indices: ttnn.Tensor
    schedule: ttnn.Tensor
    groups: ttnn.Tensor
    config: DownReturnConfig
    experts_per_rank: int = 13

    @property
    def rows(self):
        return int(self.groups.shape[0])


def _allocate(mesh, shape, dtype=UINT):
    return ttnn.empty(shape, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)


def _validate(tensor, mesh, shape, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    if (
        tensor.device() != mesh
        or tensor.memory_config() != DRAM
        or tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.layout != layout
    ):
        raise ValueError(f"Expected a DRAM tensor of shape {shape}, type {dtype}, layout {layout} on the EP32 mesh")


def prepare_layout(selectors, ranks, config=DownReturnConfig(), *, experts_per_rank=13, capacity_tiles=None):
    """Assign activation rows before Gate/Up. This is the routing stage.

    Bind experts_per_rank to the local width of both expert tables. It
    selects the input record format, independently of program tuning.
    The default keeps the original physical-slot interface.

    selectors is the gathered [1,1,32*S,16] uint32 table. With 12 experts
    per rank, words 0..5 contain a low-half logical ID and a high-half BF16
    gate coefficient. With 13, the high half is the physical slot and words
    6..11 contain FP32 coefficients. Both use 0xffff for an invalid ID.
    ranks holds the local mesh rank in word zero on each device.

    With dense_layout the same header can also be the first 16 words
    of each 1,376-word activation packet. Both layouts are row-major.
    The caller supplies its existing activation and weight tensors.

    Omit capacity_tiles for arbitrary routes, including trace replay. A
    smaller limit is checked on every rank in eager mode before returning
    a placement. It cannot be revalidated on replay and is not capturable.
    Use the same placement for gather, Gate/Up and Down.
    With dynamic reduction, indices still refer to original packet positions.
    The inverse record also carries the output address.
    """
    if type(experts_per_rank) is not int or experts_per_rank not in (12, 13):
        raise ValueError("EP32 requires 12 native or 13 physical experts per rank")
    mesh = selectors.device()
    if tuple(mesh.shape) != (8, 4):
        raise ValueError("EP32 requires an 8 by 4 mesh")
    rows = int(selectors.shape[-2]) // ORIGINS
    if not 32 <= rows <= 4096 or rows % 32:
        raise ValueError("Expected a multiple of 32 origin rows in [32, 4096]")
    width = int(selectors.shape[-1])
    dense = config.dense_layout
    if width != 16 and not (dense and width == 1376):
        raise ValueError("Expected a 16-word route or a dense-layout activation packet")
    _validate(selectors, mesh, (1, 1, ORIGINS * rows, width), UINT)
    _validate(ranks, mesh, (1, 1, 1, 16), UINT)
    units = rows // config.unit
    movers = 2 if dense else 1
    cores = min(64, units // movers)
    workers = cores * movers
    stride = (units + workers - 1) // workers
    # 32 origins cancel the 32 rows per tile. Each internal expert
    # boundary adds at most one tile, per call or per placement unit.
    padding = experts_per_rank - 1
    bound = 6 * rows + padding if dense else units * (6 * config.unit + padding)
    limit = bound if capacity_tiles is None else capacity_tiles
    if type(limit) is not int or not 1 <= limit <= (bound if dense else units * config.bank):
        raise ValueError("Invalid capacity in padded tiles")
    if limit < bound and ttnn.is_trace_capture_active(mesh):
        raise ValueError("A captured EP32 placement needs capacity for every possible route")
    ends = _allocate(mesh, (1, 16))
    indices = _allocate(mesh, (limit, 32))
    schedule = _allocate(mesh, (units, 32))
    groups = _allocate(mesh, (rows, 512))
    outputs = ExpertPlacement(ends, indices, schedule, groups, config, experts_per_rank)
    tensors = [selectors, ranks, ends, indices, schedule, groups]
    opts = (rows, units, workers, stride, config.batch_rows // config.unit, limit, config.bank, config.unit)
    if dense:
        opts += (min(16, config.batch_rows) // config.unit, movers, width * 4)
    key = (
        opts,
        experts_per_rank,
        config.dynamic_reduction,
        config.balance_reduction_slots,
        tensor_signature(tensors),
    )
    plans = workspace(mesh).layouts
    if key in plans:
        ttnn.bringup.run_prepared(plans[key], tensors)
        return _check_capacity(outputs, bound)
    coords = [ttnn.CoreCoord(w % 8, w // 8) for w in range(cores)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    common = [t.buffer_address() for t in tensors]
    rt = ttnn.RuntimeArgs()
    for w, c in enumerate(coords):
        rt[c.x][c.y] = [w]
        common.append(pack(mesh.worker_core_from_logical_core(c)))

    defines = [("EP32_EXPERTS", str(experts_per_rank))]
    if dense:
        defines.extend(
            [
                ("NEARBY_RETURN", str(int(config.dynamic_reduction))),
                ("BALANCE_REDUCTION_SLOTS", str(int(config.balance_reduction_slots))),
            ]
        )

    def assign(side):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / ("place_dense.cpp" if dense else "place.cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            config=ttnn.ReaderConfigDescriptor() if side == 0 else ttnn.WriterConfigDescriptor(),
            defines=defines + [("PLACEMENT_DM", str(side))] if dense else defines,
            common_runtime_args=common,
            runtime_args=rt,
            compile_time_args=[*opts, *tensor_args(tensors)],
        )

    total = 128 + stride * config.unit * 32 * 128 + 2 * units * 128 + ((limit + workers - 1) // workers) * 128
    desc = ttnn.ProgramDescriptor(
        kernels=[assign(side) for side in range(movers)],
        cbs=[circular_buffer(grid, side, total // 64, 64, UINT) for side in range(movers)],
        semaphores=[ttnn.SemaphoreDescriptor(id=j, core_ranges=grid, initial_value=0) for j in range(3 * movers)],
    )
    where = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(7, 3))
    program = ttnn.MeshProgramDescriptor({where: desc})
    prepared = ttnn.bringup.prepare_program(program, tensors)
    if prepared.patch_count == len(tensors) * movers:
        plans[key] = prepared
        ttnn.bringup.run_prepared(prepared, tensors)
    else:
        ttnn.generic_op(tensors, program)
    return _check_capacity(outputs, bound)


def _check_capacity(placement, bound):
    limit = int(placement.indices.shape[0])
    if limit < bound:
        # Reading one control page per rank is only needed when an eager
        # caller has requested less space than the worst-case route.
        for rank, page in enumerate(ttnn.get_device_tensors(ttnn.from_device(placement.ends))):
            needed = int(ttnn.to_torch(page).reshape(-1)[0].item())
            if needed > limit:
                raise ValueError(f"EP32 rank {rank} needs {needed} tiles, capacity is {limit}")
    return placement


def tensor_signature(tensors):
    return tuple((tuple(t.shape), t.dtype, t.layout) for t in tensors)
