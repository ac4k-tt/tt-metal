# SPDX-License-Identifier: Apache-2.0
"""DSpark Top3 router dispatch and expert scheduling over shared EP4 scratch."""

from pathlib import Path

_WRITER = Path(__file__).resolve().with_name("draft_front_kernels") / "send.cpp"


def _draft_routes(grid, indices, weights, activity=None, *, rows=12):
    import ttnn

    from ..buffers import circular_buffer

    fields = (indices, weights) if activity is None else (indices, weights, activity)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(_WRITER.with_name("draft_routes.cpp")),
        core_ranges=grid,
        compile_time_args=[v for t in fields for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
        common_runtime_args=[t.buffer_address() for t in fields],
        config=ttnn.ReaderConfigDescriptor(),
    )
    flags = [("DRAFT_ROWS", "20")] if rows == 20 else []
    if activity is not None:
        flags.append(("DRAFT_ACTIVITY", "1"))
    reader.defines = flags
    return ttnn.ProgramDescriptor(
        kernels=[reader],
        cbs=[circular_buffer(grid, 15, 1, rows * (32 + 128), ttnn.uint32)],
        semaphores=[ttnn.SemaphoreDescriptor(id=2, core_ranges=grid, initial_value=0)],
    )


def dispatch(front, op, x, *, draft_routes, window=None):
    import ttnn

    from ..draft_router import Dispatch

    if front.mesh != op.mesh or front.buffers is not op.buffers:
        raise ValueError("FusedFront must share the routed scratch buffers")
    source_rows = window[0].capacity.rows if window is not None else None
    width = 20 if op.h8.rows == 80 else 12

    if isinstance(draft_routes, Dispatch):
        router = draft_routes.program
        route_inputs = draft_routes.tensors
    else:
        router = _draft_routes(front.grid, *draft_routes, rows=width)
        route_inputs = draft_routes
    sparse, ids, scores = op.buffers.tt_dispatch_output_tensors
    # The router owns CB15. Each sender stages its half of X in CB16,
    # followed by the shared mapping and both planes of metadata.
    size = (width // 2) * 10240 + 384 * 2 + 2 * width * 16
    scratch = ttnn.CBDescriptor(
        total_size=size,
        core_ranges=front.grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=32)],
    )
    inputs = [x, op.mapping, sparse, op.indices, op.scores]
    addresses = [t.buffer_address() for t in (*inputs, op.records, ids, scores)]
    # A wide exchange owns 20 rows. Narrow users address the padded 12-row mailbox.
    start = getattr(op, "route_start", 0)
    rows = int(op.indices.shape[0])
    if not 0 <= start < rows <= 32 or tuple(op.scores.shape) != tuple(op.indices.shape):
        raise ValueError("invalid fused router audit window")
    if window is not None:
        # An exposed audit tensor is in source order even when just slot 1 is live.
        # The internal 12-row mailbox of a 24-row graph is window-local.
        flags = [("ROUTE_WINDOW", "1")] if rows == source_rows else []
    else:
        flags = [("ROUTE_WINDOW", "1")] if rows != width else []
    if window is None and rows != width:
        addresses.extend([start, min(12, rows - start)])
    if width == 20:
        flags.append(("DRAFT_ROWS", "20"))
    flags.append(("ROUTED_TOP_K", "3"))
    ct = [v for t in inputs for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    mesh_program = ttnn.MeshProgramDescriptor()
    for coord, src, heads, links, args in front.endpoints.values():
        kernels = list(router.kernels)
        first = len(kernels)
        for i, worker in enumerate(front.workers):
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
        for i, worker in enumerate(front.workers):
            fabric = ttnn.setup_routing_plane_connection(
                *front.fabric_args, src, heads, links[i], program, first + i, worker
            )
            program.kernels[first + i].runtime_args[worker.x][worker.y].extend(fabric)
        mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
    from .moe_verify_rows import bind_window

    inputs = [x, *route_inputs, op.mapping, op.records, op.indices, op.scores, sparse, scores, ids]
    ttnn.generic_op(*bind_window(inputs, mesh_program, window))
    return sparse, ids


def joined(front, op, x, shared, partial, *, draft_routes, window=None):
    import ttnn

    from .draft_tail import build_joined_return_tail
    from .moe_partial import _check, _check_joined_output
    from .moe_verify_rows import bind_window

    source_rows = window[0].capacity.rows if window is not None else int(shared.shape[2])
    _check(shared, front.mesh, (1, 1, source_rows, 5120), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _check_joined_output(partial, op.return_workspace)
    sparse, ids = dispatch(front, op, x, window=window, draft_routes=draft_routes)
    prepare = op.h8.build_owner_prepare(sparse, ids, op.axis, compact=False)
    ttnn.generic_op(*bind_window(*prepare, window, owners=True))
    experts = op.h8.build_streamed_experts(op.gate_up, op.down, op.expert_progress, experts=32)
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
        dispatch_rows=20 if op.h8.rows == 80 else 12,
    )
