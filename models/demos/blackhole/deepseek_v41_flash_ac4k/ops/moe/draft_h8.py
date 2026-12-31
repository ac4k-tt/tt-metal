# SPDX-License-Identifier: Apache-2.0
"""DSpark H8 programs over the existing owner activation, plan and return buffers."""

from pathlib import Path

import ttnn

from ..attn_front.front import _merged_set
from ..buffers import circular_buffer
from .moe_h8 import _A, _B, _BANKS, _EXPERTS, _G, _KERNELS, _PANEL_ORDER, _WORKERS, _check, _shard

_WIDE_PREPARE = Path(__file__).resolve().with_name("draft_h8_kernels") / "owner_prepare.cpp"


def draft_view(verify_h8, rows):
    """Reuse the 48/96-row allocation. Only the active extent and the programs change."""
    if not verify_h8.dispatched or verify_h8.share_rows or (verify_h8.rows, rows) not in ((48, 48), (96, 80)):
        raise ValueError("Draft must bind the matching single or paired Verify owner")
    if rows == 80:
        layout = _shard(_WORKERS[:48], [2, 5120], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    else:
        layout = _shard(_A[:8], [48, 640], ttnn.TensorMemoryLayout.WIDTH_SHARDED)
    if verify_h8.hidden.memory_config() != layout or tuple(verify_h8.hidden.shape) != (verify_h8.rows, 5120):
        raise ValueError("incompatible H8 activation shard layout for Draft")
    return DraftH8(verify_h8, rows)


class DraftH8:
    """Plan DSpark's 32 local experts in the first 32 entries of each 96-ID owner range."""

    worker_cores = tuple(_WORKERS)

    def __init__(self, workspace, rows):
        self.rows = rows
        self.mesh = workspace.mesh
        self.groups = workspace.groups
        self.reuse_weights = workspace.reuse_weights
        self.hidden = workspace.hidden
        self.plan = workspace.plan
        self.slots = workspace.slots
        self.return_plan = workspace.return_plan

    def build_rank_prepare(self, x, ids, first_expert):
        if first_expert not in (0, 96, 192, 288):
            raise ValueError("expected the first expert of one EP4 owner")
        mesh = self.mesh
        # B8 uses the 12-row mailbox with three invalid slots after Top3.
        # B16 has four dense 20-row sources and three physical ID columns.
        rows = self.rows
        slots = 3 if rows == 80 else 6
        _check(x, mesh, (1, rows, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        memory = ids.memory_config()
        if (
            memory.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            or memory.buffer_type != ttnn.BufferType.L1
            or memory.shard_spec.grid.num_cores() != 1
            or tuple(memory.shard_spec.shape) != (rows, slots)
        ):
            raise ValueError("dispatch IDs must reside on one drain core with an aligned L1 row per token")
        _check(ids, mesh, (1, rows, slots), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, memory)
        (core,) = ttnn.corerange_to_cores(memory.shard_spec.grid, row_wise=True)
        drain = mesh.worker_core_from_logical_core(core)
        workers = _merged_set(_WORKERS)
        rt = ttnn.RuntimeArgs()
        coords = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in _A]
        for index, (col, row) in enumerate(_WORKERS):
            bank = col - 2
            args = [
                x.buffer_address(),
                ids.buffer_address(),
                first_expert,
                self.plan.buffer_address(),
                self.hidden.buffer_address(),
                self.return_plan.buffer_address(),
                bank,
                row,
                drain.x,
                drain.y,
            ]
            if rows == 80:
                args.append(index)
            elif row == 0:
                for helper in (coords[8 + bank], coords[16 + bank]):
                    args.extend((helper.x, helper.y))
            rt[col][row] = args
        flags = [("STREAM_EXPERTS", str(self.groups))]
        common = []
        if rows == 80:
            common = [p.x | p.y << 16 for p in coords]
            flags.append(("DRAFT_ROWS", "20"))
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(_WIDE_PREPARE if rows == 80 else _KERNELS / "owner_prepare.cpp"),
            common_runtime_args=common,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            runtime_args=rt,
            compile_time_args=list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
            defines=flags,
            config=ttnn.WriterConfigDescriptor(),
        )
        program = ttnn.ProgramDescriptor(
            kernels=[kernel],
            cbs=[circular_buffer(workers, 15, 1, rows * 32, ttnn.uint16)],
            semaphores=[ttnn.SemaphoreDescriptor(id=2, core_ranges=workers, initial_value=0)],
        )
        return [x, ids, self.hidden, self.plan, self.return_plan], program

    def build_owner_prepare(self, x, ids, cluster_axis, *, compact=False):
        mesh = self.mesh
        if compact or cluster_axis not in (0, 1) or mesh.shape[cluster_axis] != 4:
            raise ValueError("Draft requires four EP owners and a full dispatch view")
        program = ttnn.MeshProgramDescriptor()
        for owner in range(4):
            first = [0, 0]
            last = [mesh.shape[0] - 1, mesh.shape[1] - 1]
            first[cluster_axis] = last[cluster_axis] = owner
            region = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*first), ttnn.MeshCoordinate(*last))
            tensors, program[region] = self.build_rank_prepare(x, ids, owner * _EXPERTS)
        return tensors, program

    def build_experts(self, gate_up, down4, *, expert_progress=None, mesh_coordinate=None, experts=_EXPERTS):
        if expert_progress is not None and (
            self.slots.memory_config() != ttnn.L1_MEMORY_CONFIG
            or expert_progress.mesh != self.mesh
            or mesh_coordinate is None
        ):
            raise ValueError("streamed returns require dispatched L1 owner slots and a chip coordinate")
        if experts not in (32, _EXPERTS):
            raise ValueError("invalid H8 expert count")
        for table, pages in ((gate_up, 2880), (down4, 1440)):
            _check(
                table,
                self.mesh,
                (1, 1, experts * pages * 32, 32),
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
            # Shared H8 runtime ABI keeps the upper-row destinations at word 84 and
            # the nine ring-credit recipients at 100. Unused subtotal words are zero.
            args = [*base, bank, 0, *lower, self.plan.buffer_address(), *senders]
            args += [0] * (84 - len(args))
            args += [*upper, *panels]
            args.extend(flatten(return_cores))
            table[col, 8] = table[col, 9] = table[2 + _PANEL_ORDER[bank], 4] = args
            if bank == 0:
                table[2 + _PANEL_ORDER[8], 4] = [*args[:6], 8, *args[7:]]

        a, b = _merged_set(_A), _merged_set(_B)
        activations, inbox = _merged_set(_G + _B), _merged_set(_A + _G)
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
        flags.append(("H8_DRAM_RETURN", "1"))

        row_sites = []
        if self.rows == 80:
            row_sites = [a | (b << 16) for a, b in (xy(*p) for p in _WORKERS[:48])]

        def add(name, points, config):
            rt = ttnn.RuntimeArgs()
            for x, y in points:
                rt[x][y] = table[x, y]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(_KERNELS / f"{name}.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=_merged_set(points),
                    runtime_args=rt,
                    compile_time_args=ct
                    + (list(ttnn.TensorAccessorArgs(self.slots).get_compile_time_args()) if name == "b_writer" else []),
                    common_runtime_args=(
                        expert_progress.writer_args(mesh_coordinate)
                        if expert_progress is not None and name == "b_writer"
                        else row_sites
                        if name == "a_reader"
                        else []
                    ),
                    config=config,
                    defines=[
                        *flags,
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
            if role == "panel":
                # Draft splits the original Gate/Up dot across eight banks.
                # CB4 holds FP32 partial sums. Route copy_tile directly to
                # DST so unpacking through SrcA cannot round them to TF32.
                modes = [ttnn.UnpackToDestMode.Default] * 64
                modes[4] = ttnn.UnpackToDestMode.UnpackToDestFp32
                math.unpack_to_dest_mode = modes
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

        workers = _merged_set(_WORKERS)
        semaphores = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=workers, initial_value=0) for i in [*range(11), 14, 11, 12]
        ]
        if expert_progress is not None:
            # All four senders acknowledge this invocation's final owner-slot read on every Down writer.
            semaphores.append(
                ttnn.SemaphoreDescriptor(
                    id=15, core_ranges=_merged_set([*_B, *expert_progress.senders]), initial_value=0
                )
            )
        else:
            # The legacy Fabric return starts on (0..3,0). Stop all four BRISCs until
            # both Down halves for every bank have drained their writes for this invocation.
            # A writers on (2..3,0) already participate. Two waiters cover (0..1,0).
            waiters = _merged_set(return_cores[:2])
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(_KERNELS / "return_fence.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=waiters,
                    config=ttnn.WriterConfigDescriptor(),
                )
            )
            semaphores.append(
                ttnn.SemaphoreDescriptor(id=13, core_ranges=_merged_set(return_cores + _B), initial_value=0)
            )
        return [self.hidden, gate_up, down4, self.slots, self.plan], ttnn.ProgramDescriptor(
            kernels=kernels, cbs=cbs, semaphores=semaphores
        )

    def build_streamed_experts(self, gate_up, down4, progress, *, experts=32):
        """Bind each chip's actual NoC addresses for the four co-resident Fabric readers."""
        program = ttnn.MeshProgramDescriptor()
        for r in range(self.mesh.shape[0]):
            for c in range(self.mesh.shape[1]):
                coordinate = ttnn.MeshCoordinate(r, c)
                region = ttnn.MeshCoordinateRange(coordinate, coordinate)
                tensors, program[region] = self.build_experts(
                    gate_up, down4, expert_progress=progress, mesh_coordinate=coordinate, experts=experts
                )
        return [*tensors, progress.cursor], program
