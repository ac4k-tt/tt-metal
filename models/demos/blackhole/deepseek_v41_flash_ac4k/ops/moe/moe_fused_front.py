# SPDX-License-Identifier: Apache-2.0
"""Fused Router + 2-link TORUS_XY EP4 dispatch front for DeepSeek V4.1 Flash Verify MoE.

Create FusedFront(routed) once for an ordered scratch group, then call
front.joined(routed, h_tok, shared, partial) in place of forward_partial(...,
defer_joined=True). The returned descriptor is consumed by moe_verify.compose.
The single router_dispatch program replaces separate router and dispatch programs.
"""

from pathlib import Path

from ...fabric_compat import mesh_args

_WRITER = Path(__file__).resolve().with_name("moe_fused_front_kernels") / "send.cpp"


def routes(source, destinations):
    """Share each first hop between EP peers, using separate links for the two writers.

    destinations contains (node, direction, available links), in same-lane EP order.
    """
    if len(destinations) != 4 or not 0 <= source < 4:
        raise ValueError("expected four EP endpoints")
    slots, heads, links, by_direction = [], [], [], {}
    for ep, (node, direction, choices) in enumerate(destinations):
        if ep == source:
            slots.append(0)
            continue
        if direction is None:
            raise ValueError("missing EP route")
        if direction not in by_direction:
            by_direction[direction] = len(heads)
            heads.append(node)
            links.append(set(choices))
        slot = by_direction[direction]
        slots.append(slot)
        links[slot].intersection_update(choices)
    if any(len(group) < 2 for group in links):
        raise ValueError("two distinct common forwarding links required per direction")
    return slots, heads, tuple([sorted(group)[i] for group in links] for i in range(2))


def _core(tensor, shape):
    import ttnn

    mem = tensor.memory_config()
    if (
        mem.buffer_type != ttnn.BufferType.L1
        or mem.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        or tuple(mem.shard_spec.shape) != shape
    ):
        raise ValueError(f"expected L1 shard {shape}")
    (core,) = ttnn.corerange_to_cores(mem.shard_spec.grid, row_wise=True)
    return core


class FusedFront:
    def __init__(self, op):
        import ttnn

        mesh = op.mesh
        if (
            tuple(mesh.shape) != (4, 8)
            or op.axis != 0
            or getattr(op, "owner_pairs", None) is not None
            or not op.join_return_tail
            or op.expert_progress is None
        ):
            raise ValueError("requires the streamed joined path on an EP4 x ETP8 mesh")
        if ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_2D_TORUS_XY:
            raise ValueError("FusedFront requires FABRIC_2D_TORUS_XY")
        if ttnn.get_tt_fabric_max_payload_size_bytes() < 10240:
            raise ValueError("each hidden row must fit in one packet")
        self.mesh, self.buffers = mesh, op.buffers
        self.fabric_args = mesh_args(ttnn, mesh)
        self.workers = [ttnn.CoreCoord(i, 8) for i in range(2)]
        self.grid = ttnn.CoreRangeSet({ttnn.CoreRange(*self.workers)})
        records = _core(op.records, (12, 16))
        if (records.x, records.y) != (0, 8):
            raise ValueError("router records must reside on D0 (0, 8)")
        sparse, ids, scores = op.buffers.tt_dispatch_output_tensors
        self.drain = _core(ids, (48, 6))
        other = _core(scores, (48, 6))
        if (self.drain.x, self.drain.y) != (other.x, other.y):
            raise ValueError("the two metadata shards must share the H8 drain core")
        if (
            tuple(sparse.shape) != (1, 48, 5120)
            or sparse.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or ids.dtype != ttnn.uint16
            or scores.dtype != ttnn.bfloat16
        ):
            raise ValueError("expected the 48-row DRAM sparse output and L1 metadata buffers")
        self.sync = [ttnn.create_global_semaphore(mesh, self.grid, 0) for _ in range(5)]
        self.addresses = [ttnn.get_global_semaphore_address(word) for word in self.sync]
        self.endpoints = {}
        resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
        for lane in range(8):
            coords = [ttnn.MeshCoordinate(ep, lane) for ep in range(4)]
            nodes = [mesh.get_fabric_node_id(c) for c in coords]
            for ep, (coord, src) in enumerate(zip(coords, nodes)):
                choices = [
                    (node, None, ())
                    if peer == ep
                    else (
                        node,
                        ttnn.get_eth_forwarding_direction(*self.fabric_args, src, node),
                        ttnn.get_forwarding_link_indices(*self.fabric_args, src, node),
                    )
                    for peer, node in enumerate(nodes)
                ]
                slots, heads, links = routes(ep, choices)
                args = []
                for worker in self.workers:
                    row = [ep * 8 + lane, *self.addresses]
                    for node, dest, slot in zip(nodes, coords, slots):
                        receiver = resolve(mesh, dest, worker)
                        drain = resolve(mesh, dest, self.drain)
                        row.extend(
                            [int(node.chip_id), int(node.mesh_id), slot, receiver.x, receiver.y, drain.x, drain.y]
                        )
                    args.append(row)
                self.endpoints[ep, lane] = coord, src, heads, links, args
        ttnn.synchronize_device(mesh)

    def dispatch(self, op, x, *, window=None, targets=None, upper=None, shared_program=None):
        import ttnn
        from .router_records import build_ep4_router

        if self.mesh != op.mesh or self.buffers is not op.buffers:
            raise ValueError("FusedFront must share the routed scratch buffers")
        source_rows = window[0].capacity.rows if window is not None else None
        paired = upper is not None
        if paired and (source_rows != 24 or window[1] != 0 or targets is not None):
            raise ValueError("paired dispatch starts at window zero on a four-slot graph")
        router = build_ep4_router(x, op.router_weight, op.ranking_bias, source_rows=source_rows, paired=paired)
        sparse, ids, scores = op.buffers.tt_dispatch_output_tensors if targets is None else targets
        # CB15 remains first. Each D stages six X rows per window and one mapping.
        # D0 packs two 192-byte metadata arrays per window.
        size = (2 if paired else 1) * (6 * 10240 + 2 * 192) + 384 * 2
        scratch = ttnn.CBDescriptor(
            total_size=size,
            core_ranges=self.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=32)],
        )
        inputs = [x, op.mapping, sparse, op.indices, op.scores]
        addresses = [t.buffer_address() for t in (*inputs, op.records, ids, scores)]
        # Only the audit fields use the caller's logical row range. Dispatch always uses 12 rows.
        start = getattr(op, "route_start", 0)
        rows = int(op.indices.shape[0])
        if not 0 <= start < rows <= 32 or tuple(op.scores.shape) != tuple(op.indices.shape):
            raise ValueError("invalid fused router audit window")
        if window is not None:
            # An exposed audit tensor is in source order even when just slot 1 is live.
            # The internal 12-row mailbox of a 24-row graph is window-local.
            flags = [("ROUTE_WINDOW", "1")] if rows == source_rows else []
        else:
            flags = [("ROUTE_WINDOW", "1")] if rows != 12 else []
        if window is None and rows != 12:
            addresses.extend([start, min(12, rows - start)])
        if paired:
            upper_sparse, upper_ids, upper_scores, upper_records = upper
            addresses.extend(t.buffer_address() for t in (upper_sparse, upper_records, upper_ids, upper_scores))
            flags.append(("PAIRED_DISPATCH", "1"))
        ct = [v for t in inputs for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        mesh_program = ttnn.MeshProgramDescriptor()
        for coord, src, heads, links, args in self.endpoints.values():
            kernels = list(router.kernels)
            first = len(kernels)
            for i, worker in enumerate(self.workers):
                rt = ttnn.RuntimeArgs()
                rt[worker.x][worker.y] = list(args[i])
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(_WRITER),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=ttnn.CoreRangeSet({ttnn.CoreRange(worker, worker)}),
                        compile_time_args=[i, len(heads), *ct],
                        defines=flags,
                        common_runtime_args=addresses,
                        runtime_args=rt,
                        config=ttnn.WriterConfigDescriptor(),
                    )
                )
            program = ttnn.ProgramDescriptor(
                kernels=kernels, cbs=[*router.cbs, scratch], semaphores=list(router.semaphores)
            )
            for i, worker in enumerate(self.workers):
                fabric = ttnn.setup_routing_plane_connection(*self.fabric_args, src, heads, links[i], program, first + i, worker)
                program.kernels[first + i].runtime_args[worker.x][worker.y].extend(fabric)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
        from .moe_verify_rows import bind_window

        inputs = [
            x, op.router_weight, op.ranking_bias, op.mapping, op.records, op.indices, op.scores, sparse, scores, ids
        ]
        if paired:
            inputs.extend(upper)
        front = bind_window(inputs, mesh_program, window)
        if shared_program is not None:
            from .shared_verify import join

            front = join(front, shared_program)
        ttnn.generic_op(*front)
        return sparse, ids

    def joined(self, op, x, shared, partial, *, window=None, shared_program=None):
        import ttnn
        from .moe_partial import (
            _check,
            _check_joined_output,
            build_joined_return_tail,
        )

        from .moe_verify_rows import bind_window

        source_rows = window[0].capacity.rows if window is not None else 12
        _check(shared, self.mesh, (1, 1, source_rows, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        _check_joined_output(partial, op.return_workspace)
        sparse, ids = self.dispatch(op, x, window=window, shared_program=shared_program)
        compact = window is not None and not op.h8.share_rows and op.h8.rows == 48
        if compact:
            experts = op.h8.build_streamed_experts(
                op.gate_up, op.down, op.expert_progress, dispatch=(sparse, ids, op.axis, None)
            )
        else:
            prepare = op.h8.build_owner_prepare(sparse, ids, op.axis, compact=compact)
            ttnn.generic_op(*bind_window(*prepare, window, owners=True))
            experts = op.h8.build_streamed_experts(op.gate_up, op.down, op.expert_progress)
        return build_joined_return_tail(
            op.h8.slots,
            op.h8.return_plan,
            op.source_slots,
            op.records,
            shared,
            partial,
            workspace=op.return_workspace,
            experts=experts,
            source_rows=source_rows,
            progress=op.expert_progress,
        )
