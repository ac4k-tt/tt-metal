# SPDX-License-Identifier: Apache-2.0
"""Owner-local, unweighted H8 expert packet for one ETP8 lane.

Device math and the bank/NoC ABI follow the two-row slots-only variant.
Static specialization retains its streamed Gate/Up, SwiGLU and native Down4
paths. The prepare stage derives offsets, active IDs and original slots on chip.
"""

from pathlib import Path

import torch

import ttnn

from ..buffers import circular_buffer

_KERNELS = Path(__file__).resolve().with_name("moe_h8_kernels")
_ROWS, _SLOTS, _EXPERTS, _BANKS = 6, 6, 96, 8
_GROUPS = _ROWS * _SLOTS
# 10 ready words per group, header, 97 offsets, 96 expert IDs, 36 original hits.
_A = [(x, y) for y in (0, 1, 2) for x in range(2, 10)]
_G = [(x, 4) for x in range(2, 11)]
_B = [(x, y) for y in (8, 9) for x in range(2, 10)]
_WORKERS = _A + _G + _B
_PANEL_ORDER = (8, 1, 6, 3, 4, 5, 2, 7, 0)


def _grid(points):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in points])


def _shard(points, shape, layout):
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(_grid(points), shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _check(tensor, mesh, shape, dtype, layout, config):
    if (
        not ttnn.is_tensor_storage_on_device(tensor)
        or not tensor.is_allocated()
        or tensor.device() != mesh
        or tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.layout != layout
        or tensor.memory_config() != config
    ):
        raise ValueError(f"expected allocated {dtype} tensor {shape} in the required layout and memory on this mesh")


class H8ExpertProgress:
    """Publish each expert after all Down stripes are visible to the four local Fabric senders."""

    def __init__(self, mesh, senders):
        points = tuple((p.x, p.y) for p in senders)
        grid = mesh.compute_with_storage_grid_size()
        if (
            len(set(points)) != 4
            or len(points) != 4
            or not set(_WORKERS).isdisjoint(points)
            or any(not (0 <= x < grid.x and 0 <= y < grid.y) for x, y in points)
        ):
            raise ValueError("four distinct Fabric senders must fit outside the H8 worker grid")
        self.mesh = mesh
        self.senders = points
        self.completed = ttnn.create_global_semaphore(mesh, _grid(_B), 0)
        self.planned = ttnn.create_global_semaphore(mesh, _grid(points), 0)
        # Each sender holds sixteen cumulative stripe counts and its previous expert count at index 16.
        self.cursor = ttnn.from_torch(
            torch.zeros(4, 32, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=_shard(points, [1, 32], ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        )
        ttnn.synchronize_device(mesh)

    @property
    def return_args(self):
        return ttnn.get_global_semaphore_address(self.planned), self.cursor.buffer_address()

    def writer_args(self, coordinate):
        resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
        sites = [resolve(self.mesh, coordinate, ttnn.CoreCoord(x, y)) for x, y in self.senders]
        return [
            ttnn.get_global_semaphore_address(self.completed),
            *self.return_args,
            *(p.x | (p.y << 8) for p in sites),
        ]


class H8Experts:
    """Hold native packet X/plan/slot storage across ordered invocations.

    Input X and the 12 current D0 records are source-owned. first_row selects a
    six-row packet. The two builders return (I/O, ProgramDescriptor) for a single
    owner program region. The caller may distribute regions across a mesh. Forward
    applies one first_expert on all participating chips and runs the two stages in order.
    Output [slot=6,row=6,hidden=5120] is unweighted BF16, width-sharded on B[8].
    Nonlocal packet slots are zero. With dispatched=True, build_owner_prepare takes
    one or two live 48-row dispatches. build_experts writes selected
    [slot,global_row,hidden] interleaved pages. l1_return places the owner scratch
    in L1. return_plan identifies the valid pages.
    Dispatched readers reuse cold pages between consecutive H8 blocks of one expert within this call.
    Both modes own scratch and require an ordered command queue.
    """

    worker_cores = tuple(_WORKERS)

    def __init__(self, mesh, *, dispatched=False, share_rows=False, l1_return=False, reuse_weights=None, paired=False):
        size = mesh.compute_with_storage_grid_size()
        if mesh.arch() != ttnn.device.Arch.BLACKHOLE or mesh.dram_grid_size().x != 8 or size.x < 11 or size.y < 10:
            raise ValueError("native H8 requires a Blackhole with 8 DRAM banks and at least an 11x10 worker grid")
        self.mesh = mesh
        height, width = ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.WIDTH_SHARDED
        self.records_config = _shard([(0, 8)], [12, 16], height)

        def alloc(shape, dtype, config):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, config)

        if share_rows and not dispatched:
            raise ValueError("exact row reuse requires a full dispatched workspace")
        if l1_return and not dispatched:
            raise ValueError("L1 return pages require a dispatched workspace")
        self.reuse_weights = dispatched if reuse_weights is None else reuse_weights
        self.share_rows = share_rows
        self.dispatched = dispatched
        if paired and (not dispatched or share_rows or not l1_return):
            raise ValueError("paired owners require two unaliased windows and L1 return slots")
        self.rows = 96 if paired else 48 if dispatched else _ROWS
        # Each expert contributes at most seven padding rows to the eight-row blocks.
        self.groups = (self.rows * _SLOTS + 7 * _EXPERTS) // 8 if dispatched else _GROUPS
        scatter_words = 2 * _SLOTS * self.rows + 2 if share_rows else 0
        words = (10 * self.groups + 195 + _SLOTS * self.rows + scatter_words + 7) // 8 * 8
        if share_rows:
            self.aliases = alloc([48, 8], ttnn.uint32, _shard([_WORKERS[-1]], [48, 8], height))
        hidden_memory = _shard(_WORKERS[:48], [2, 5120], height) if paired else _shard(_A[:8], [self.rows, 640], width)
        self.hidden = alloc([self.rows, 5120], ttnn.bfloat16, hidden_memory)
        self.plan = alloc([len(_WORKERS), words], ttnn.uint32, _shard(_WORKERS, [1, words], height))
        if dispatched:
            self.slots = alloc(
                [6, self.rows, 5120], ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG if l1_return else ttnn.DRAM_MEMORY_CONFIG
            )
            return_words = 208 + 6 * self.rows
            self.return_plan = alloc([1, return_words], ttnn.uint32, _shard([_B[0]], [1, return_words], height))
        else:
            self.slots = alloc([_SLOTS, _ROWS, 5120], ttnn.bfloat16, _shard(_B[:8], [_GROUPS, 640], width))

    def build_rank_prepare(self, x, ids, first_expert, *, upper=None, compact=False):
        """Bind one rank's live 48-row CCL shard to a native H8 plan and source-return records."""
        mesh = self.mesh
        if not self.dispatched or first_expert not in (0, 96, 192, 288):
            raise ValueError("expected a dispatched workspace and the first expert of one EP4 owner")
        _check(x, mesh, (1, 48, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        memory = ids.memory_config()
        if (
            memory.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            or memory.buffer_type != ttnn.BufferType.L1
            or memory.shard_spec.grid.num_cores() != 1
            or tuple(memory.shard_spec.shape) != (48, 6)
        ):
            raise ValueError("dispatch IDs must reside on one drain core with a [48,6] L1 shard")
        _check(ids, mesh, (1, 48, 6), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, memory)
        coords = ttnn.corerange_to_cores(memory.shard_spec.grid, row_wise=True)
        drain = mesh.worker_core_from_logical_core(coords[0])
        ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        workers = _grid(_WORKERS)
        rt = ttnn.RuntimeArgs()
        coords = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in _WORKERS]
        helpers = [n for core in coords[:-1] for n in (core.x, core.y)]
        for index, (col, row) in enumerate(_WORKERS):
            rt[col][row] = [
                x.buffer_address(),
                ids.buffer_address(),
                first_expert,
                self.plan.buffer_address(),
                self.hidden.buffer_address(),
                self.return_plan.buffer_address(),
                col - 2,
                row,
                drain.x,
                drain.y,
            ]
            if self.rows == 96:
                rt[col][row].append(index)
            elif self.share_rows:
                rt[col][row].extend([index, self.aliases.buffer_address(), coords[-1].x, coords[-1].y, *helpers])
            elif row == 0:
                bank = col - 2
                rt[col][row].extend(
                    [*helpers[(8 + bank) * 2 : (8 + bank) * 2 + 2], *helpers[(16 + bank) * 2 : (16 + bank) * 2 + 2]]
                )
        flags = [("STREAM_EXPERTS", str(self.groups))]
        semaphores = [ttnn.SemaphoreDescriptor(id=2, core_ranges=workers, initial_value=0)]
        tensors = [x, ids, self.hidden, self.plan, self.return_plan]
        if upper is not None and self.rows != 96:
            raise ValueError("two dispatch views require a paired workspace")
        common = []
        if self.rows == 96:
            x1, ids1 = (x, ids) if upper is None else upper
            _check(x1, mesh, (1, 48, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
            _check(ids1, mesh, (1, 48, 6), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, memory)
            common = [x1.buffer_address(), ids1.buffer_address(), *(p.x | p.y << 16 for p in coords[:24])]
            if upper is None:
                flags.append(("SINGLE_DISPATCH", "1"))
            else:
                tensors.extend(upper)
        scratch_bytes = 48 * 32
        if self.share_rows:
            flags.append(("H8_SHARE_ROWS", "1"))
            semaphores.extend(ttnn.SemaphoreDescriptor(id=i, core_ranges=workers, initial_value=0) for i in (0, 1))
            scratch_bytes = 2 * 48 * 32 + 2 * 10240 + 32
            tensors.append(self.aliases)
        if compact and (self.share_rows or self.rows != 48):
            raise ValueError("compact preparation requires a single unaliased window")
        if self.rows == 96:
            source = "paired_prepare.cpp"
            # One aligned ID record per row, followed by a compact (expert, hit) list.
            scratch_bytes = self.rows * (16 + _SLOTS * 4)
        else:
            source = "window_prepare.cpp" if compact else "owner_prepare.cpp"
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / source),
            common_runtime_args=common,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            runtime_args=rt,
            compile_time_args=ct,
            defines=flags,
            config=ttnn.WriterConfigDescriptor(),
        )
        program = ttnn.ProgramDescriptor(
            kernels=[kernel], cbs=[circular_buffer(workers, 15, 1, scratch_bytes, ttnn.uint16)], semaphores=semaphores
        )
        return tensors, program

    def build_owner_prepare(self, x, ids, cluster_axis, *, upper=None, compact=False):
        """Build one rank-specific 48-row plan per owner along the model's EP4 axis."""
        mesh = self.mesh
        if cluster_axis not in (0, 1) or mesh.shape[cluster_axis] != 4:
            raise ValueError("owner preparation requires an EP4 mesh axis")
        program = ttnn.MeshProgramDescriptor()
        for owner in range(4):
            first = [0, 0]
            last = [mesh.shape[0] - 1, mesh.shape[1] - 1]
            first[cluster_axis] = last[cluster_axis] = owner
            region = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*first), ttnn.MeshCoordinate(*last))
            tensors, program[region] = self.build_rank_prepare(x, ids, owner * _EXPERTS, upper=upper, compact=compact)
        return tensors, program

    def build_prepare(self, x, records, *, first_expert, first_row=0):
        if self.dispatched:
            raise ValueError("use build_owner_prepare for dispatched inputs")
        _check(x, self.mesh, (12, 1, 1, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        _check(records, self.mesh, (12, 16), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.records_config)
        if first_expert not in (0, 96, 192, 288) or not 0 <= first_row <= 6:
            raise ValueError("select one of four EP owners and six consecutive source rows within 0..11")
        drain = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 8))
        common = [
            x.buffer_address(),
            records.buffer_address(),
            first_expert,
            first_row,
            drain.x,
            drain.y,
            self.plan.buffer_address(),
            self.hidden.buffer_address(),
            self.slots.buffer_address(),
        ]
        rt = ttnn.RuntimeArgs()
        for col, row in _WORKERS:
            rt[col][row] = [*common, col - 2, row]
        workers = _grid(_WORKERS)
        prep = ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / "prepare.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            runtime_args=rt,
            defines=[("STREAM_EXPERTS", str(_GROUPS))],
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args(),
            config=ttnn.WriterConfigDescriptor(),
        )
        return [x, records, self.hidden, self.plan, self.slots], ttnn.ProgramDescriptor(
            kernels=[prep], cbs=[circular_buffer(workers, 15, 1, 192, ttnn.uint16)], semaphores=[]
        )

    def build_experts(self, gate_up, down4, *, expert_progress=None, mesh_coordinate=None, owner=None):
        if expert_progress is not None and (
            not self.dispatched
            or self.slots.memory_config() != ttnn.L1_MEMORY_CONFIG
            or expert_progress.mesh != self.mesh
            or mesh_coordinate is None
        ):
            raise ValueError("streamed returns require dispatched L1 owner slots and a chip coordinate")
        for table, pages in ((gate_up, 2880), (down4, 1440)):
            _check(
                table,
                self.mesh,
                (1, 1, _EXPERTS * pages * 32, 32),
                ttnn.bfloat4_b,
                ttnn.TILE_LAYOUT,
                ttnn.DRAM_MEMORY_CONFIG,
            )

        def xy(col, row):
            p = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(col, row))
            return [p.x, p.y]

        def flatten(points):
            return [n for col, row in points for n in xy(col, row)]

        panels = flatten([(2 + p, 4) for p in _PANEL_ORDER])
        lower, upper, senders = flatten(_B[:8]), flatten(_B[8:]), flatten(_A)
        base = [
            self.hidden.buffer_address(),
            gate_up.buffer_address(),
            down4.buffer_address(),
            self.slots.buffer_address(),
            self.rows,
            0,
        ]
        table = {}
        return_cores = [(x, 0) for x in range(4)]
        for bank in range(_BANKS):
            col = 2 + bank
            for lane in range(3):
                table[col, lane] = [
                    *base,
                    bank,
                    lane,
                    *lower,
                    self.plan.buffer_address(),
                    *xy(col, 0),
                    *panels,
                    *xy(col, 9),
                ]
            # Shared runtime ABI keeps the upper-row destinations at word 84 and
            # the nine ring-credit recipients at 100. Unused subtotal words are zero.
            args = [*base, bank, 0, *lower, self.plan.buffer_address(), *senders]
            args += [0] * (84 - len(args))
            args += [*upper, *panels]
            if self.dispatched:
                args.extend(flatten(return_cores))
            table[col, 8] = table[col, 9] = table[2 + _PANEL_ORDER[bank], 4] = args
            if bank == 0:
                table[2 + _PANEL_ORDER[8], 4] = [*args[:6], 8, *args[7:]]

        a, b = _grid(_A), _grid(_B)
        activations, inbox = _grid(_G + _B), _grid(_A + _G)
        cbs = [
            circular_buffer(inbox, 4, 4 * 18, 4096, ttnn.float32),
            circular_buffer(a, 0, 20, 2048, ttnn.bfloat16),
            circular_buffer(a, 1, 240, 576, ttnn.bfloat4_b),
            circular_buffer(a, 2, 2, 4096, ttnn.float32),
            circular_buffer(a, 7, 32, 1280, ttnn.bfloat16),
            circular_buffer(b, 3, 360, 576, ttnn.bfloat4_b),
            circular_buffer(activations, 5, 9 * 18, 2048, ttnn.bfloat16),
            circular_buffer(b, 6, 20, 2048, ttnn.bfloat16),
            circular_buffer(activations, 10, 2, 2048, ttnn.bfloat16),
        ]
        kernels = []
        ct = [3, *range(10), 1, 0, 0, 24, 10]
        flags = [("STREAM_EXPERTS", str(self.groups)), ("COLD_RING", "18"), ("PAIRED_DOWN_READERS", "9")]

        if expert_progress is not None:
            flags.append(("H8_EXPERT_PROGRESS", "1"))
        if self.reuse_weights:
            flags.append(("H8_REUSE_WEIGHT_PAGES", "1"))
        if self.dispatched:
            flags.append(("H8_DRAM_RETURN", "1"))
        if self.share_rows:
            flags.append(("H8_SHARE_ROWS", "1"))

        row_sites = []
        if self.rows == 96:
            row_sites = [a | (b << 16) for a, b in (xy(*p) for p in _WORKERS[:48])]

        extra = []
        if owner is not None:
            if not self.dispatched or self.share_rows or not self.reuse_weights:
                raise ValueError("fused preparation requires dispatched, unaliased H8")
            x0, ids0, first, upper = owner
            if first not in (0, 96, 192, 288) or (upper is not None) != (self.rows == 96):
                raise ValueError("owner input does not match Verify capacity")
            x1, ids1 = upper if upper is not None else (x0, ids0)
            for data, ids in ((x0, ids0), (x1, ids1)):
                _check(data, self.mesh, (1, 48, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
                _check(ids, self.mesh, (1, 48, 6), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ids0.memory_config())
            storage = ids0.memory_config()
            if (
                storage.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
                or storage.buffer_type != ttnn.BufferType.L1
                or tuple(storage.shard_spec.shape) != (48, 6)
            ):
                raise ValueError("the ID drain must be an aligned 48-row L1 shard")
            (drain,) = ttnn.corerange_to_cores(storage.shard_spec.grid, row_wise=True)
            dx, dy = xy(drain.x, drain.y)
            targets = [xx | (yy << 16) for xx, yy in (xy(*point) for point in _A)]
            prep_common = [
                first,
                self.return_plan.buffer_address(),
                dx | (dy << 16),
                x0.buffer_address(),
                x1.buffer_address(),
                ids0.buffer_address(),
                ids1.buffer_address(),
                *targets,
            ]
            prep_ct = list(ttnn.TensorAccessorArgs(x0).get_compile_time_args())
            extra = [x0, ids0, self.return_plan]
            if upper is not None:
                extra.extend(upper)
            cbs.append(circular_buffer(_grid(_WORKERS), 15, 1, self.rows * 40, ttnn.uint16))

        def add(name, points, config):
            rt = ttnn.RuntimeArgs()
            for x, y in points:
                rt[x][y] = table[x, y]
            compile_args = list(ct)
            if self.dispatched and name == "b_writer":
                compile_args.extend(ttnn.TensorAccessorArgs(self.slots).get_compile_time_args())
            common = (
                expert_progress.writer_args(mesh_coordinate)
                if expert_progress is not None and name == "b_writer"
                else row_sites
                if name == "a_reader"
                else []
            )
            local_flags = []
            if self.dispatched and name == "a_reader":
                local_flags.append(("H8_SUSTAINED", "1"))
            if owner is not None:
                if name.endswith("_writer"):
                    # All worker lists are homogeneous in runtime-arg count.
                    offset = len(table[points[0]])
                    local_flags = [
                        ("H8_OWNER_COMMON", str(len(common))),
                        ("H8_OWNER_CT", str(len(compile_args))),
                        ("H8_OWNER_WORKER", str(offset)),
                    ]
                    if upper is not None:
                        local_flags.append(("H8_OWNER_PAIRED", "1"))
                    compile_args.extend(prep_ct)
                    common = [*common, *prep_common]
                    for point in points:
                        assert len(table[point]) == offset
                        rt[point[0]][point[1]] = [*table[point], _WORKERS.index(point)]
                else:
                    local_flags.append(("H8_WAIT_OWNER", "1"))
                if name == "a_reader" or name.endswith("_writer"):
                    local_flags.append(("H8_EARLY_GU", "16"))
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(_KERNELS / f"{name}.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=_grid(points),
                    runtime_args=rt,
                    compile_time_args=compile_args,
                    common_runtime_args=common,
                    config=config,
                    defines=[
                        *flags,
                        *local_flags,
                        *([("OWNED_Y_SHARD", "1")] if name in ("b_compute", "b_writer") else []),
                        *([("PAIRED_X_ROWS", "1")] if name == "a_reader" and row_sites else []),
                    ],
                )
            )

        noc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        for role, pts in (("a", _A), ("b", _B), ("panel", _G)):
            math = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=role == "b"
            )
            add(role + "_compute", pts, math)
            for bank_zero in (False,) if role == "panel" else (False, True):
                work = pts if role == "panel" else [(x, y) for x, y in pts if (x == 2) == bank_zero]
                if role != "panel":
                    add(
                        role + "_reader",
                        work,
                        ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc[int(bank_zero)]
                        ),
                    )
                add(
                    role + "_writer",
                    work,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc[int(not bank_zero)]
                    ),
                )

        workers = _grid(_WORKERS)
        semaphores = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=workers, initial_value=0) for i in [*range(11), 14, 11, 12]
        ]
        if expert_progress is not None:
            # All four senders acknowledge this invocation's final owner-slot read on every Down writer.
            semaphores.append(
                ttnn.SemaphoreDescriptor(id=15, core_ranges=_grid([*_B, *expert_progress.senders]), initial_value=0)
            )
        elif self.dispatched:
            # The legacy Fabric return starts on (0..3,0). Stop all four BRISCs until
            # both Down halves for every bank have drained their writes for this invocation.
            # A writers on (2..3,0) already participate. Two waiters cover (0..1,0).
            waiters = _grid(return_cores[:2])
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(_KERNELS / "return_fence.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=waiters,
                    config=ttnn.WriterConfigDescriptor(),
                )
            )
            semaphores.append(ttnn.SemaphoreDescriptor(id=13, core_ranges=_grid(return_cores + _B), initial_value=0))
        return [self.hidden, gate_up, down4, self.slots, *extra, self.plan], ttnn.ProgramDescriptor(
            kernels=kernels, cbs=cbs, semaphores=semaphores
        )

    def build_streamed_experts(self, gate_up, down4, progress, *, dispatch=None):
        """Bind each chip's actual NoC addresses for the four co-resident Fabric readers."""
        program = ttnn.MeshProgramDescriptor()
        for r in range(self.mesh.shape[0]):
            for c in range(self.mesh.shape[1]):
                coordinate = ttnn.MeshCoordinate(r, c)
                region = ttnn.MeshCoordinateRange(coordinate, coordinate)
                owner = None
                if dispatch is not None:
                    x, ids, axis, upper = dispatch
                    owner = (x, ids, (r, c)[axis] * _EXPERTS, upper)
                tensors, program[region] = self.build_experts(
                    gate_up, down4, expert_progress=progress, mesh_coordinate=coordinate, owner=owner
                )
        return [*tensors, progress.cursor], program

    def forward(self, x, records, gate_up, down4, *, first_expert, first_row=0):
        ttnn.generic_op(*self.build_prepare(x, records, first_expert=first_expert, first_row=first_row))
        ttnn.generic_op(*self.build_experts(gate_up, down4))
        return self.slots
