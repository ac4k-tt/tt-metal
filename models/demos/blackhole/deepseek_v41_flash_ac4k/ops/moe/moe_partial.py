# SPDX-License-Identifier: Apache-2.0
"""The 12-row routed MoE partial before ETP8 reduction, with caller-owned DRAM inputs."""

from pathlib import Path

import torch

import ttnn
from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers

from .moe_partial_kernels.record_tail import (
    build_record_tail,
    tail_core_placement,
)
from .moe_tail import make_col_tensor, moe_tail
from .router_records import allocate_router_records, build_router_records

GATE_PAGES = 2880
DOWN_PAGES = 1440

# These 16 Blackhole workers are disjoint from the four return senders and the producer markers.
_JOINED_TAIL_WORKERS = (
    (2, 2),
    (3, 2),
    (4, 2),
    (5, 2),
    (7, 2),
    (0, 3),
    (1, 3),
    (2, 3),
    (1, 5),
    (0, 7),
    (1, 7),
    (2, 7),
    (3, 7),
    (9, 9),
    (10, 9),
    (11, 9),
)

_STREAMED_TAIL_WORKERS = (
    (0, 3),
    (1, 3),
    (2, 3),
    (1, 5),
    (0, 7),
    (1, 7),
    (2, 7),
    (3, 7),
    (10, 9),
    (11, 9),
    (3, 3),
    (4, 3),
    (5, 3),
    (6, 3),
    (7, 3),
    (10, 0),
)

_KERNEL = Path(__file__).resolve().with_name("moe_partial_kernels") / "dispatch_fields.cpp"


def _option(name, value, default=None):
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean or None")
    return value


def _check(tensor, mesh, shape, dtype, layout, memory=None):
    if (
        not ttnn.is_tensor_storage_on_device(tensor)
        or not tensor.is_allocated()
        or tensor.device() != mesh
        or tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.layout != layout
        or tensor.memory_config() != (ttnn.DRAM_MEMORY_CONFIG if memory is None else memory)
    ):
        raise ValueError(
            f"expected an allocated {dtype} {layout} tensor in the requested memory {shape} on the same mesh"
        )


def _check_joined_output(out, workspace):
    """The ETP8 consumer can read the producer stripes in place."""
    memory = out.memory_config()
    if memory != ttnn.DRAM_MEMORY_CONFIG:
        if memory.buffer_type != ttnn.BufferType.L1 or memory.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED:
            raise ValueError("joined output requires interleaved DRAM or width-sharded L1")
        spec = memory.shard_spec
        cores = tuple((c.x, c.y) for c in ttnn.corerange_to_cores(spec.grid, row_wise=True))
        if (
            spec.orientation != ttnn.ShardOrientation.ROW_MAJOR
            or len(cores) not in (16, 32)
            or tuple(spec.shape) != (32, 5120 // len(cores))
            or any(tuple(v) != cores for v in workspace.consumer_workers.values())
        ):
            raise ValueError("L1 partial must match the ordered tail workers and their equal-width stripes")
    _check(out, workspace.mesh, (1, 1, 12, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT, memory)


def build_joined_return_tail(
    partials,
    plan,
    slots,
    records,
    shared,
    out,
    *,
    workspace,
    experts=None,
    progress=None,
    source_rows=12,
    upper_records=None,
):
    """Bind owner pages, source records and caller-owned DRAM or sharded L1 partial to a single EP program."""
    from .moe_return import build_return_to_sources

    if (experts is None) != (progress is None):
        raise ValueError("streamed expert descriptors and their progress workspace must be supplied together")
    options = {} if progress is None else {"expert_progress": progress.return_args}
    if partials.shape[1] == 96 and upper_records is None:
        options["single_window_view"] = True
    io, senders = build_return_to_sources(
        partials, plan, slots, cluster_axis=workspace.axis, workspace=workspace, notify_consumers=True, **options
    )
    _check(shared, workspace.mesh, (1, 1, source_rows, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _check_joined_output(out, workspace)
    tails = build_record_tail(
        slots,
        records,
        shared,
        out,
        worker_cores=workspace.consumer_workers,
        return_fence=workspace.consumer_fence,
        upper_records=upper_records,
        single_slot=source_rows == 6,
    )
    headers = [records] if upper_records is None else [records, upper_records]
    return combine_return_tail(workspace, experts, io, senders, tails, headers, shared, out)


def combine_return_tail(workspace, experts, io, senders, tails, headers, shared, out):
    """Keep the H8, EP return and weighted tail descriptors in a single mesh program."""
    result = ttnn.MeshProgramDescriptor()
    for r, c in workspace.consumer_workers:
        coord = ttnn.MeshCoordinate(r, c)
        region = ttnn.MeshCoordinateRange(coord, coord)
        stages = [senders[region], tails[region]]
        if experts is not None:
            stages.insert(0, experts[1][region])
        result[region] = ttnn.ProgramDescriptor(
            kernels=[k for stage in stages for k in stage.kernels],
            cbs=[cb for stage in stages for cb in stage.cbs],
            semaphores=[s for stage in stages for s in stage.semaphores],
        )
    upstream = [] if experts is None else experts[0]
    return [*upstream, *io, *headers, shared, out], result


class MoEPartial:
    """An EP4 operator for one ETP8 lane or the full model's four EP groups and eight ETP shards.

    The weight tensors contain this rank's 96 compact [5120,288] gate/up and [288,5120] Down4
    shards from the checkpoint loader. Return is TILE BF16 [1,1,12,5120] in DRAM or producer L1.
    Persistent scratch is shared by invocations on the model's ordered command queue.
    """

    def __init__(
        self,
        router_weight,
        ranking_bias,
        gate_up,
        down,
        *,
        down4=True,
        buffers=None,
        mapping=None,
        tail_worker_cores=None,
        join_return_tail=None,
        stream_expert_return=None,
        l1_return=None,
        source_l1=None,
        source_l1_shards=8,
        share_rows=None,
        reuse_weights=None,
        paired_owner=False,
    ):
        if not down4:
            raise ValueError("native H8 owner requires the checkpoint loader's down4 ordering")
        mesh = router_weight.device()
        shape = tuple(mesh.shape)
        if shape not in ((4, 8), (4, 1), (1, 4)):
            raise ValueError("expected logical model mesh (4,8) or a four-owner ETP8 lane")
        self.axis = 1 if shape == (1, 4) else 0
        self.mesh = mesh
        join_return_tail = _option("join_return_tail", join_return_tail)
        stream = _option("stream_expert_return", stream_expert_return, False)
        self.expert_progress = None
        if stream:
            if join_return_tail is False:
                raise ValueError("streamed native experts require a joined return and tail")
            join_return_tail = True
        if join_return_tail is True and tail_worker_cores is None:
            tail_worker_cores = _STREAMED_TAIL_WORKERS if stream else _JOINED_TAIL_WORKERS
        self.tail_worker_cores = tail_core_placement(mesh, tail_worker_cores)
        self.router_weight, self.ranking_bias = router_weight, ranking_bias
        self.gate_up, self.down, self.down4 = gate_up, down, down4
        # The model can construct its shared workspace from either graph.
        draft = tuple(router_weight.shape) == (1, 1, 5120, 128)
        if draft:
            _check(router_weight, mesh, (1, 1, 5120, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            _check(ranking_bias, mesh, (1, 1, 1, 128), ttnn.float32, ttnn.TILE_LAYOUT)
        else:
            _check(router_weight, mesh, (1, 1, 61440, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            _check(ranking_bias, mesh, (1, 1, 1, 384), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        local_experts = 32 if draft else 96
        for table, pages in ((gate_up, GATE_PAGES), (down, DOWN_PAGES)):
            _check(table, mesh, (1, 1, local_experts * pages * 32, 32), ttnn.bfloat4_b, ttnn.TILE_LAYOUT)
        self.records = allocate_router_records(mesh)

        def fields(dtype):
            # The dispatch reader stages each 12-byte input in a 16-byte L1 CB page.
            # A DRAM source requires aligned NoC reads and corrupts three of four rows.
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape([12, 1, 1, 6]), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
            )

        self.indices, self.scores = fields(ttnn.uint16), fields(ttnn.bfloat16)
        self.col = make_col_tensor(mesh)
        if mapping is None:
            # The CCL reads row [source, :] of a replicated logical-device lookup.
            # Every selected expert stays on the originating ETP lane.
            owner = torch.arange(384) // 96
            destinations = (
                [owner] * 4 if shape[0] * shape[1] == 4 else [owner * 8 + lane for _ in range(4) for lane in range(8)]
            )
            mapping = ttnn.from_torch(
                torch.stack(destinations).int(),
                device=mesh,
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
        self.mapping = mapping
        self.buffers = (
            buffers
            if buffers is not None
            else _TTMoEDecodeBuffers(
                mesh,
                mesh_shape=shape,
                cluster_axis=self.axis,
                batch_per_device=12,
                hidden_size=5120,
                effective_experts_k=6,
                shard_dim=0,
                compute_tilize_drain_core=ttnn.CoreCoord(1, 5),
            )
        )
        self.source_slots = self.buffers.tt_combine_output
        use_source_l1 = _option("source_l1", source_l1, False)
        if use_source_l1:
            from .moe_return import source_slot_memory_config

            self.source_slots = ttnn.allocate_tensor_on_device(
                ttnn.Shape([6, 12, 5120]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                mesh,
                source_slot_memory_config(source_l1_shards),
            )

        from .moe_h8 import H8Experts
        from .moe_return import ReturnWorkspace

        self.h8 = H8Experts(
            mesh,
            dispatched=True,
            share_rows=_option("share_rows", share_rows, True),
            reuse_weights=_option("reuse_weights", reuse_weights),
            l1_return=_option("l1_return", l1_return, False),
            paired=paired_owner,
        )
        sender_options = {"sender_origin": (8, 3)} if stream else {}
        self.return_workspace = ReturnWorkspace(mesh, self.axis, producer_row=8, **sender_options)
        self.owner_pairs = None

        self.join_return_tail = False
        if (
            self.tail_worker_cores is not None
            and self.h8.slots.memory_config() == ttnn.L1_MEMORY_CONFIG
            and use_source_l1
            and join_return_tail is not False
        ):
            ws = self.return_workspace
            placement = self.tail_worker_cores
            if not isinstance(placement, dict):
                placement = {(r, c): placement for r in range(shape[0]) for c in range(shape[1])}
            occupied = {(core.x, core.y) for core in ws.cores} | {(x, ws.producer_row) for x in range(8)}
            if (
                all(len(cores) in (16, 32) and occupied.isdisjoint(cores) for cores in placement.values())
                and ttnn.get_tt_fabric_max_payload_size_bytes() >= 10240
                and (shape == (1, 4) or join_return_tail is True)
            ):
                ws.bind_consumers(placement)
                self.join_return_tail = True
        if join_return_tail and not self.join_return_tail:
            raise ValueError(
                "joined return needs native L1 slots, a whole-row Fabric payload and 16 or 32 disjoint tail workers"
            )

        if stream:
            from .moe_h8 import H8ExpertProgress

            if any(
                not set(self.h8.worker_cores).isdisjoint(points)
                for points in self.return_workspace.consumer_workers.values()
            ):
                raise ValueError("streamed source tail workers must be disjoint from the native experts")
            self.expert_progress = H8ExpertProgress(mesh, self.return_workspace.cores)

    def build_router_stage(self, x, *, worker_placement=None):
        """Return (I/O tensors, program) for native routing plus ordered CCL fields, without submitting it.

        The model's 12 source records and short L1 fields are allocated once by this operator.
        The optional placement map relocates the 36 arithmetic workers while retaining the records at (0,8).
        """
        p = build_router_records(
            x, self.router_weight, self.ranking_bias, self.records, worker_placement=worker_placement
        )
        drain = ttnn.CoreCoord(0, 8)
        args = ttnn.RuntimeArgs()
        args[drain.x][drain.y] = [t.buffer_address() for t in (self.records, self.indices, self.scores)]
        fields = ttnn.KernelDescriptor(
            kernel_source=str(_KERNEL),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}),
            runtime_args=args,
            compile_time_args=[
                v for t in (self.indices, self.scores) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()
            ],
            config=ttnn.WriterConfigDescriptor(),
        )
        program = ttnn.ProgramDescriptor(kernels=[*p.kernels, fields], cbs=p.cbs, semaphores=p.semaphores)
        return [x, self.router_weight, self.ranking_bias, self.records, self.indices, self.scores], program

    def build_record_tail_stage(
        self, slots, shared, out, *, worker_cores=None, stream_slots=None, stream_writer=None, return_fence=None
    ):
        """Bind this generation's L1 route records and returned source slots and DRAM shared/Y to the 16-row tail.

        All three arguments use the caller's existing buffers. Return (I/O tensors, program)
        for direct submission or composition with every worker and page address already bound.
        """
        memory = None
        if slots.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            from .moe_return import (
                _source_slot_shards,
                source_slot_memory_config,
            )

            shards = _source_slot_shards(slots.memory_config())
            memory = source_slot_memory_config(8 if shards is None else shards)
        _check(slots, self.mesh, (6, 12, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, memory)
        for tensor in (shared, out):
            _check(tensor, self.mesh, (1, 1, 12, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        cores = self.tail_worker_cores if worker_cores is None else worker_cores
        program = build_record_tail(
            slots,
            self.records,
            shared,
            out,
            worker_cores=cores,
            stream_slots=stream_slots,
            stream_writer=stream_writer,
            return_fence=return_fence,
        )
        return [slots, self.records, shared, out], program

    def forward(self, x, shared):
        return self.forward_partial(x, shared)

    def forward_partial(self, x, shared, *, output_tensor=None, defer_joined=False):
        """Optionally write a joined partial into ordered producer L1 stripes for ETP reduction."""
        if defer_joined and output_tensor is None:
            raise ValueError("a deferred descriptor requires caller-owned output storage")
        _check(x, self.mesh, (12, 1, 1, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        _check(shared, self.mesh, (1, 1, 12, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        ttnn.generic_op(*self.build_router_stage(x))
        if output_tensor is None:
            return self.forward_after_router(x, shared)
        return self.forward_after_router(x, shared, output_tensor=output_tensor, defer_joined=defer_joined)

    def forward_after_router(self, x, shared, *, output_tensor=None, defer_joined=False):
        """Dispatch, compute, return and fold after the current source records and ordered CCL fields are ready."""
        _check(x, self.mesh, (12, 1, 1, 5120), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        _check(shared, self.mesh, (1, 1, 12, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if defer_joined and (output_tensor is None or self.expert_progress is None):
            raise ValueError("deferred composition requires streamed experts and an explicit output")
        if output_tensor is not None:
            if not self.join_return_tail:
                raise ValueError("a caller-owned partial requires the joined return path")
            _check_joined_output(output_tensor, self.return_workspace)
            if output_tensor is shared or (
                output_tensor.memory_config() == shared.memory_config()
                and output_tensor.buffer_address() == shared.buffer_address()
            ):
                raise ValueError("partial must have its own storage")
        from .decode import dispatch

        sparse, ids, _ = dispatch(x, self.indices, self.scores, self.mapping, self.buffers, axis=self.axis)
        from .moe_return import return_to_sources

        slots = self.source_slots
        ttnn.generic_op(*self.h8.build_owner_prepare(sparse, ids, self.axis))
        experts = None
        if self.expert_progress is None:
            ttnn.generic_op(*self.h8.build_experts(self.gate_up, self.down))
        else:
            experts = self.h8.build_streamed_experts(self.gate_up, self.down, self.expert_progress)
        if self.join_return_tail:
            out = self._allocate_output() if output_tensor is None else output_tensor
            joined = build_joined_return_tail(
                self.h8.slots,
                self.h8.return_plan,
                slots,
                self.records,
                shared,
                out,
                workspace=self.return_workspace,
                experts=experts,
                progress=self.expert_progress,
            )
            if defer_joined:
                return joined
            ttnn.generic_op(*joined)
            return out
        return_to_sources(
            self.h8.slots, self.h8.return_plan, slots, cluster_axis=self.axis, workspace=self.return_workspace
        )
        if self.tail_worker_cores is not None or slots.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            out = self._allocate_output()
            ttnn.generic_op(*self.build_record_tail_stage(slots, shared, out))
            return out
        return moe_tail(
            slots, self.scores, self.indices, self.mapping, self.col, fold=shared, expert_shards_in_every_column=True
        )

    def _allocate_output(self):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 12, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
