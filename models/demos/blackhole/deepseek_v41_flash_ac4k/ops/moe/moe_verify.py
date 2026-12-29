# SPDX-License-Identifier: Apache-2.0
"""EP4 x ETP8 Verify MoE stages and program composition."""

import weakref
from copy import copy
from pathlib import Path


def layout(tail_workers, base=None):
    """Extra publishers use free cores adjacent to the source slots, away from H8 and ETP."""
    if base is None:
        from .moe_partial import _STREAMED_TAIL_WORKERS

        base = _STREAMED_TAIL_WORKERS
    points = list(base)
    if tail_workers == 32:
        points += [(10, 1), (11, 1), (10, 2), (11, 2), (0, 4), (1, 4), (11, 4), (0, 5)]
        points += [(x, 5) for x in range(2, 10)]
    if tail_workers not in (16, 32) or len(points) != tail_workers or len(set(points)) != tail_workers:
        raise ValueError("expected 16 or 32 disjoint producers")
    return tuple(sorted(points, key=lambda c: (c[1], c[0])))


def make_schedule(consumers, chunk, producers=16):
    """Each event records the last local page needed before incrementing one reader fence."""
    if consumers not in (3, 6) or not 1 <= chunk <= 10:
        raise ValueError("expected one or two rails per direction and up to ten compact tiles per packet")
    if producers not in (16, 32):
        raise ValueError("expected 16 or 32 tail workers")
    width = 160 // producers
    events = [[] for _ in range(producers)]
    waits = []
    for i in range(consumers):
        first, end = 160 * i // consumers, 160 * (i + 1) // consumers
        split = first + 1 + (end - first - 1) % chunk
        waits.append([0, 0])
        for part, (start, stop) in enumerate(((first, split), (split, end))):
            for p in range(start // width, (stop + width - 1) // width):
                events[p].append((min(width, stop - width * p), i, 6 + part))
                waits[i][part] += 1
    return events, waits


def enable(kernel, flag):
    if flag not in Path(kernel.kernel_source).read_text():
        raise ValueError(f"missing {flag} support in {kernel.kernel_source}")
    kernel.defines = [*kernel.defines, (flag, "1")]


def compose(
    mesh, upstream, partial, output, op, producer_cores, *, require_return=True, planes=None, overlap_release=False
):
    """Compose H8 experts + per-expert return + record tail + ETP8 torus all-reduce into one generic_op."""
    import ttnn

    inputs, producer = upstream
    readers = op.torus_cores
    page_bytes = op.packed_bytes
    chunk = min(op.pipeline_tiles, ttnn.get_tt_fabric_max_payload_size_bytes() // page_bytes)
    events, waits = make_schedule(len(readers), chunk, len(producer_cores))
    width = 160 // len(producer_cores)

    def xy(c):
        return c.x, c.y

    shape = tuple(mesh.shape)
    shards = ttnn.corerange_to_cores(partial.memory_config().shard_spec.grid, row_wise=True)
    if list(map(xy, producer_cores)) != list(map(xy, shards)):
        raise ValueError("expected all width shards in physical pack order")
    if tuple(partial.memory_config().shard_spec.shape) != (32, width * 32):
        raise ValueError("the producer must publish one stripe of full tiles per core")
    consumer = op(partial, output, defer=True)
    program = ttnn.MeshProgramDescriptor()
    resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
    for r in range(shape[0]):
        for c in range(shape[1]):
            coord = ttnn.MeshCoordinate(r, c)
            region = ttnn.MeshCoordinateRange(coord, coord)
            left, right = producer[region], consumer[region]
            before, after = list(left.kernels), list(right.kernels)
            occupied = {xy(w) for k in before for w in ttnn.corerange_to_cores(k.core_ranges, row_wise=True)}
            if any(xy(w) in occupied for w in readers):
                raise ValueError("ETP readers must be disjoint from experts, EP returns and tail")
            senders = [k for k in before if Path(k.kernel_source).name == "return_rows.cpp"]
            if len(senders) != (4 if require_return else 0):
                raise ValueError("every EP return channel must participate in the VC0 release fence")
            sites = [resolve(mesh, coord, w) for w in readers]
            releases = 0
            for sender in senders:
                if "RETURN_NOTIFY_WORKERS" not in dict(sender.defines):
                    raise ValueError("missing sender completion notifications")
                # Other users of the shared workspace retain the original
                # close-before-notify fence, including the three-plane path.
                if planes is None and not overlap_release:
                    enable(sender, "RETURN_NOTIFY_AFTER_CLOSE")
                elif sender.compile_time_args[4]:  # Remote returns alone own a Fabric connection.
                    args = list(sender.common_runtime_args)
                    sender.defines = [
                        *sender.defines,
                        ("ETP_RELEASE_ARG", str(len(args))),
                        ("ETP_READERS", str(len(sites))),
                    ]
                    sender.common_runtime_args = [*args, *(p.x | (p.y << 8) for p in sites)]
                    releases += 1
            if planes is not None:
                from .stream_slots import bind

                bind(mesh, coord, planes, senders, before, producer_cores, occupied | {xy(w) for w in readers})
            (writer,) = [k for k in before if Path(k.kernel_source).name == "record_tail_writer.cpp"]
            enable(writer, "PUBLISH_ETP_STRIPE")
            for index, (core, timetable) in enumerate(zip(producer_cores, events, strict=True)):
                args = writer.runtime_args[core.x][core.y]
                if list(args) != [width * index]:
                    raise ValueError("tail pack order differs from the sharded tensor")
                args.append(len(timetable))
                for last, i, fence in timetable:
                    args.extend([last, sites[i].x | (sites[i].y << 8), fence])
            read, send, _ = after
            enable(read, "ETP_WAIT_TAIL")
            enable(send, "ETP_WAIT_TAIL")
            for core, counts in zip(readers, waits, strict=True):
                read.runtime_args[core.x][core.y].extend(counts)
            # ETP may set up the connection while the tail gathers and folds.
            # Actual sends still require the original ready stripe on this rank.
            extra = []
            if releases:
                send.defines = [*send.defines, ("ETP_RELEASES", str(releases))]
                extra.append(ttnn.SemaphoreDescriptor(14, ttnn.CoreType.WORKER, op.torus_workers, 0))
            program[region] = ttnn.ProgramDescriptor(
                kernels=before + after,
                cbs=[*left.cbs, *right.cbs],
                semaphores=[*left.semaphores, *right.semaphores, *extra],
            )
    return [*inputs, output], program


def _run_windows(ws, routed, x, shared, control, out, *, shared_program=None):
    """All windows address one standard 32-row padded tile. Only mapped rows have output semantics."""
    import ttnn

    from .moe_partial import _check
    from .moe_verify_rows import MoEVerifyControl, bind_window

    if not isinstance(control, MoEVerifyControl) or control.mesh != routed.mesh or not control.windows.is_allocated():
        raise ValueError("expected persistent Verify control on the same mesh")
    # The ETP descriptor addresses standard 32x32 tiles. Expose its 12-row logical view
    # without changing the full allocation or inserting a device slice.
    shape = (1, 1, control.capacity.rows, 5120)
    _check(out, routed.mesh, shape, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    if out.buffer_address() in (x.buffer_address(), shared.buffer_address()):
        raise ValueError("dynamic Verify output must not overwrite the second window's inputs")
    view = out if control.capacity.rows == 12 else ttnn.reshape(out, [1, 1, 12, 5120], [1, 1, 32, 5120])
    if view.buffer_address() != out.buffer_address():
        raise RuntimeError("expected a metadata-only ETP output view")
    if control.paired is not None:
        control.paired.run(ws, routed, x, shared, control, view)
        return out
    collective = ws.single_slot_etp if control.capacity.slots == 1 else ws.etp.collective
    for index in range(control.capacity.waves):
        window = control, index
        upstream = ws.front.joined(routed, x, shared, ws.partial, window=window, shared_program=shared_program)
        joined = compose(routed.mesh, upstream, ws.partial, view, collective, ws.producers, planes=control)
        ttnn.generic_op(*bind_window(*joined, window))
    return out


class MoEVerify:
    """EP4 x ETP8 Verify MoE pipeline for 12 tokens per source (48 tokens total).

    Binds layer weights and persistent ordered scratch across invocations (and optionally across
    all 40 MoE layers via ``scratch=first_layer_op``). Inputs are the layer's TILE and ROW_MAJOR
    views of DRAM X; output is ``[1, 1, 12, 5120]`` DRAM BF16 with ETP8 summed on all 32 ASICs.
    """

    def __init__(
        self,
        mesh,
        weights,
        gu,
        down,
        *,
        handoff="joined",
        packet_tiles=8,
        tail_workers=16,
        scratch=None,
        fused_front=True,
    ):
        import torch

        import ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP

        from .moe_etp8 import ETP8, SHAPE
        from .moe_fused_front import FusedFront
        from .moe_partial import MoEPartial
        from .router_records import prepare_router_weight

        if handoff not in ("l1", "dram", "joined") or packet_tiles not in (2, 4, 8, 10):
            raise ValueError("unsupported ETP8 handoff or packet geometry")
        self.joined = handoff == "joined"
        if fused_front and not self.joined:
            raise ValueError("fused dispatch requires the joined return path")
        self.front = None
        self.etp = ETP8(mesh, worker_row=6 if self.joined else 0) if scratch is None else scratch.etp
        self.etp.collective.pipeline_tiles = packet_tiles
        self.shared = DSV41SharedExpertColTP(mesh, *(weights[k][384] for k in ("shared_w0", "shared_w1", "shared_w2")))
        gate = prepare_router_weight(mesh, weights["gate_weight"].to(torch.bfloat16))
        bias = ttnn.from_torch(
            weights["gate_bias"].float().reshape(1, 1, 1, 384),
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        points = layout(tail_workers)
        if scratch is not None:
            self.routed = copy(scratch.routed)
            self.routed.router_weight, self.routed.ranking_bias = gate, bias
            self.routed.gate_up, self.routed.down = gu, down
            self.front = scratch.front
            self.producers, self.partial, self.geometry = scratch.producers, scratch.partial, scratch.geometry
            return
        self.routed = MoEPartial(
            gate,
            bias,
            gu,
            down,
            down4=True,
            tail_worker_cores=points,
            join_return_tail=True,
            stream_expert_return=True,
            l1_return=True,
            source_l1=True,
            share_rows=False,
            reuse_weights=True,
        )
        if self.routed.expert_progress is None:
            raise ValueError("enable per-expert returns for the fused verify entry")
        if fused_front:
            self.front = FusedFront(self.routed)
        memory = ttnn.DRAM_MEMORY_CONFIG
        self.producers = [ttnn.CoreCoord(x, y) for x, y in points]
        if handoff != "dram":
            memory = self.etp.producer_memory(self.producers)
        self.partial = ttnn.allocate_tensor_on_device(ttnn.Shape(SHAPE), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory)
        self.geometry = self.etp.diagnostics(self.partial)
        self.geometry.update(handoff=handoff, etp_worker_row=6 if self.joined else 0)

    def forward(self, h, h_tok, *, output=None):
        """Return [1, 1, 12, 5120] DRAM BF16 per chip with the ETP8 contribution summed on each replica."""
        import ttnn

        if (
            tuple(h.shape) != (1, 1, 12, 5120)
            or h.layout != ttnn.TILE_LAYOUT
            or h.dtype != ttnn.bfloat16
            or h.device() != self.routed.mesh
            or h.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("expected the current source's tiled DRAM hidden input")
        shared = self.shared.forward(h)
        if self.joined:
            if output is None:
                output = ttnn.allocate_tensor_on_device(
                    self.partial.shape,
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                    self.routed.mesh,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
            if self.front is None:
                upstream = self.routed.forward_partial(h_tok, shared, output_tensor=self.partial, defer_joined=True)
            else:
                upstream = self.front.joined(self.routed, h_tok, shared, self.partial)
            ttnn.generic_op(
                *compose(
                    self.routed.mesh,
                    upstream,
                    self.partial,
                    output,
                    self.etp.collective,
                    self.producers,
                    overlap_release=True,
                )
            )
            ttnn.deallocate(shared)
            return output
        partial = self.routed.forward_partial(h_tok, shared, output_tensor=self.partial)
        ttnn.deallocate(shared)
        return self.etp.forward(partial, output=output)


class MoEVerifyWorkspace:
    """Single persistent L1/DRAM scratch workspace shared across all 40 EP4 x ETP8 layers on a MeshDevice."""

    def __init__(
        self, mesh, gate, bias, gu, down, *, packet_tiles=8, tail_workers=32, source_l1_shards=72, paired=False
    ):
        import ttnn

        from .moe_etp8 import ETP8, SHAPE
        from .moe_fused_front import FusedFront
        from .moe_partial import MoEPartial

        self.mesh = mesh
        self.etp = ETP8(mesh, worker_row=6)
        self.etp.collective.pipeline_tiles = packet_tiles
        # Verify and Draft share the same eight-tile packet schedule,
        # physical stripe addresses and credits on the single-slot graph.
        self.single_slot_etp = copy(self.etp.collective)
        self.single_slot_etp.compact_rows = 8
        points = layout(tail_workers)
        self.routed = MoEPartial(
            gate,
            bias,
            gu,
            down,
            down4=True,
            tail_worker_cores=points,
            join_return_tail=True,
            stream_expert_return=True,
            l1_return=True,
            source_l1=True,
            source_l1_shards=source_l1_shards,
            paired_owner=paired,
            share_rows=False,
            reuse_weights=True,
        )
        self.front = FusedFront(self.routed)
        self.producers = [ttnn.CoreCoord(x, y) for x, y in points]
        self.partial = ttnn.allocate_tensor_on_device(
            ttnn.Shape(SHAPE),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            mesh,
            self.etp.producer_memory(self.producers),
        )
        self.zero_shared = ttnn.zeros(
            list(SHAPE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.zero_tok = {
            rows: ttnn.zeros(
                [rows, 1, 1, SHAPE[-1]],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for rows in range(1, SHAPE[2])
        }
        self.plain_return_ws = None

    def is_alive(self):
        return self.partial.is_allocated() and self.zero_shared.is_allocated()


class MoEVerifyLayer:
    """Per-layer model binding of the 6-step fused EP4 x ETP8 Verify MoE operator.

    Reuses the caller layer's precomputed column-TP shared expert partial (``fold``) so shared-expert
    weights are not duplicated, shares one ``MoEVerifyWorkspace`` per ``MeshDevice`` across all 40 layers
    and decode/spec views, runs zero-overhead 12-row execution for ``T == 12``, and handles ``1 <= T < 12``
    and ``13 <= T <= 32`` buckets/views on device in a TTNN trace-capturable manner.
    """

    def __init__(self, mesh, gate, bias, gu, down, *, paired=False):
        self.mesh = mesh
        self.paired = paired
        self.gate, self.bias = gate, bias
        self.gu, self.down = gu, down
        self.ws = None
        self.routed = None
        self._workspace()

    def _workspace(self):
        # Layers own the scratch. The mesh can outlive them and is itself held
        # by the workspace, including its collectives and global semaphores.
        cached = getattr(self.mesh, "_dsv41_moe_verify_workspace", None)
        ws = cached() if cached is not None else None
        if ws is None or not ws.is_alive():
            ws = MoEVerifyWorkspace(self.mesh, self.gate, self.bias, self.gu, self.down, paired=self.paired)
            self.mesh._dsv41_moe_verify_workspace = weakref.ref(ws)
        elif ws.routed.h8.rows != (96 if self.paired else 48):
            raise ValueError("incompatible H8 owner workspace on this mesh; restart with one startup capacity")
        if self.ws is not ws:
            self.ws = ws
            self.routed = copy(ws.routed)
            self.routed.router_weight, self.routed.ranking_bias = self.gate, self.bias
            self.routed.gate_up, self.routed.down = self.gu, self.down
        return ws, self.routed

    def _run_12(self, ws, routed, x12, sh12, forced12=None):
        import ttnn

        if forced12 is not None:
            from .moe_return import ReturnWorkspace, return_to_sources
            from .moe_tail import moe_tail

            sc12, ix12 = forced12
            if ws.plain_return_ws is None:
                ws.plain_return_ws = ReturnWorkspace(self.mesh, routed.axis, producer_row=8)
            from .decode import dispatch

            sparse, ids, _ = dispatch(x12, ix12, sc12, routed.mapping, routed.buffers, axis=routed.axis)
            ttnn.generic_op(*routed.h8.build_owner_prepare(sparse, ids, routed.axis))
            ttnn.generic_op(*routed.h8.build_experts(routed.gate_up, routed.down))
            slots = routed.buffers.tt_combine_output
            return_to_sources(
                routed.h8.slots,
                routed.h8.return_plan,
                slots,
                cluster_axis=routed.axis,
                workspace=ws.plain_return_ws,
            )
            red12 = moe_tail(
                slots,
                sc12,
                ix12,
                routed.mapping,
                routed.col,
                fold=sh12,
                expert_shards_in_every_column=True,
            )
            out12 = ws.etp.forward(red12)
            ttnn.deallocate(red12)
            return out12

        out12 = ttnn.allocate_tensor_on_device(
            ws.partial.shape,
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        upstream = ws.front.joined(routed, x12, sh12, ws.partial)
        ttnn.generic_op(
            *compose(self.mesh, upstream, ws.partial, out12, ws.etp.collective, ws.producers, overlap_release=True)
        )
        return out12

    def _prepare_forced_12(self, forced, rows):
        import torch

        import ttnn

        # Conversion can alias its input. Let TTNN's reference counting release only
        # temporaries when the call returns, including on conversion/dispatch errors.
        def prepare(field, dtype, host_dtype):
            if field.dtype != dtype:
                field = ttnn.typecast(field, dtype)
            if field.layout != ttnn.ROW_MAJOR_LAYOUT:
                field = ttnn.to_layout(field, ttnn.ROW_MAJOR_LAYOUT)
            if rows < 12:
                padding = ttnn.from_torch(
                    torch.zeros(12 - rows, 1, 1, 6, dtype=host_dtype),
                    device=self.mesh,
                    dtype=dtype,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
                field = ttnn.concat([field, padding], dim=0)
            return ttnn.to_memory_config(field, ttnn.L1_MEMORY_CONFIG)

        scores, indices = forced
        return prepare(scores, ttnn.bfloat16, torch.bfloat16), prepare(indices, ttnn.uint16, torch.int32)

    def _run_chunk(self, ws, routed, x_chunk, sh_chunk, rows, forced=None):
        import ttnn

        x12 = x_chunk if rows == 12 else ttnn.concat([x_chunk, ws.zero_tok[12 - rows]], dim=0)
        if sh_chunk is None:
            sh12 = ws.zero_shared
        elif tuple(sh_chunk.shape) == (1, 1, 12, 5120):
            sh12 = sh_chunk
        else:
            sh12 = ttnn.reshape(sh_chunk, [1, 1, 12, 5120], [1, 1, 32, 5120])
        forced12 = None if forced is None else self._prepare_forced_12(forced, rows)
        try:
            out12 = self._run_12(ws, routed, x12, sh12, forced12=forced12)
        finally:
            if rows != 12:
                ttnn.deallocate(x12)
        if rows == 12:
            return out12
        out = ttnn.slice(out12, [0, 0, 0, 0], [1, 1, rows, 5120])
        ttnn.deallocate(out12)
        return out

    def allocate_routes(self, rows):
        """Per-view, row-major L1 destinations for the fused writer's existing audit writes."""
        import ttnn

        if not 1 <= rows <= 32:
            raise ValueError(f"invalid MoEVerify routing row count {rows}")
        return tuple(
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([rows, 1, 1, 6]), dtype, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.L1_MEMORY_CONFIG
            )
            for dtype in (ttnn.bfloat16, ttnn.uint16)
        )

    def forward(
        self,
        x_tokens,
        *,
        fold=None,
        forced_routing=None,
        route_outputs=None,
        control=None,
        output=None,
        shared_program=None,
    ):
        import ttnn

        ws, routed = self._workspace()
        x_shape = tuple(x_tokens.shape)
        rows = int(x_shape[0]) if len(x_shape) == 4 else -1
        if rows < 1 or rows > 32 or x_shape[1:] != (1, 1, 5120):
            raise ValueError(f"MoEVerifyLayer expects [1..32, 1, 1, 5120] token input, got {x_shape}")
        if (control is None) != (output is None):
            raise ValueError("dynamic Verify requires both slot control and a preallocated output")
        if control is not None and (rows != control.capacity.rows or forced_routing is not None or fold is None):
            raise ValueError("dynamic Verify requires startup capacity rows, shared partial and live routing")
        if shared_program is not None and (
            rows != 6 or control is None or shared_program.output is not fold or fold.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("shared dispatch requires the same six-row fold buffer")
        if route_outputs is not None:
            if forced_routing is not None:
                raise ValueError("forced routing bypasses the fused writer")
            for field, dtype in zip(route_outputs, (ttnn.bfloat16, ttnn.uint16), strict=True):
                if (
                    tuple(field.shape) != (rows, 1, 1, 6)
                    or field.dtype != dtype
                    or field.layout != ttnn.ROW_MAJOR_LAYOUT
                    or field.memory_config() != ttnn.L1_MEMORY_CONFIG
                    or field.device() != self.mesh
                    or not field.is_allocated()
                ):
                    raise ValueError("invalid MoEVerify routing output")
            # The underlying operator and its workspace are shared across batch views.
            routed = copy(routed)
            routed.scores, routed.indices = route_outputs
        own_x = x_tokens.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        x_dram = ttnn.to_memory_config(x_tokens, ttnn.DRAM_MEMORY_CONFIG) if own_x else x_tokens
        own_fold = False
        sh_dram = None
        if fold is not None:
            if fold.dtype != ttnn.bfloat16 or fold.layout != ttnn.TILE_LAYOUT:
                raise ValueError("MoEVerifyLayer fold must be a BF16 TILE tensor")
            own_fold = fold.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            sh_dram = ttnn.to_memory_config(fold, ttnn.DRAM_MEMORY_CONFIG) if own_fold else fold
        try:
            if control is not None:
                return _run_windows(ws, routed, x_dram, sh_dram, control, output, shared_program=shared_program)
            if rows <= 12:
                return self._run_chunk(ws, routed, x_dram, sh_dram, rows, forced=forced_routing)
            parts = []
            for start in range(0, rows, 12):
                stop = min(rows, start + 12)
                tc = stop - start
                if route_outputs is not None:
                    routed.route_start = start
                xc = ttnn.slice(x_dram, [start, 0, 0, 0], [stop, 1, 1, 5120])
                shc = None if sh_dram is None else ttnn.slice(sh_dram, [0, 0, start, 0], [1, 1, stop, 5120])
                fc = None
                if forced_routing is not None:
                    sc_all, ix_all = forced_routing
                    fc = (
                        ttnn.slice(sc_all, [start, 0, 0, 0], [stop, 1, 1, 6]),
                        ttnn.slice(ix_all, [start, 0, 0, 0], [stop, 1, 1, 6]),
                    )
                try:
                    parts.append(self._run_chunk(ws, routed, xc, shc, tc, forced=fc))
                finally:
                    ttnn.deallocate(xc)
                    if shc is not None:
                        ttnn.deallocate(shc)
                    if fc is not None:
                        ttnn.deallocate(fc[0])
                        ttnn.deallocate(fc[1])
            out = ttnn.concat(parts, dim=2)
            for p in parts:
                ttnn.deallocate(p)
            return out
        finally:
            if own_x:
                ttnn.deallocate(x_dram)
            if own_fold:
                ttnn.deallocate(sh_dram)
