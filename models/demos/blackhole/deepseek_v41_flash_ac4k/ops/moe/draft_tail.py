# SPDX-License-Identifier: Apache-2.0
"""Draft Top3 returns use one source fence per EP peer and one 12- or 20-row record."""

from pathlib import Path

import ttnn

from .moe_partial import _check, _check_joined_output, combine_return_tail
from .moe_partial_kernels.record_tail import RecordLayout, build_record_tail as _build_record_tail
from .moe_return import build_return_to_sources

_READER = Path(__file__).resolve().with_name("draft_tail_kernels") / "record_tail.cpp"


def build_record_tail(slots, records, shared, out, *, dispatch_rows, **options):
    """Always consume exactly three ordered planes, including inactive rows with absent expert IDs."""
    if dispatch_rows not in (12, 20):
        raise ValueError("Draft uses one 12- or 20-row source exchange")
    wide = (("DRAFT_ROWS", "20"),) if dispatch_rows == 20 else ()
    layout = RecordLayout(
        rows=dispatch_rows,
        topk=3,
        reader=_READER,
        reader_flags=(("ROUTED_TOP_K", "3"), *wide),
        writer_flags=wide,
    )
    return _build_record_tail(slots, records, shared, out, records_layout=layout, **options)


def build_joined_return_tail(
    partials, plan, slots, records, shared, out, *, workspace, experts, progress, source_rows, dispatch_rows
):
    """Bind the Draft owner view without reshaping or copying the Verify scratch tensors."""
    io, senders = build_return_to_sources(
        partials,
        plan,
        slots,
        cluster_axis=workspace.axis,
        workspace=workspace,
        notify_consumers=True,
        expert_progress=progress.return_args,
        single_window_view=partials.shape[1] == 96,
        packed_view=(3, 20) if dispatch_rows == 20 else None,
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
        dispatch_rows=dispatch_rows,
        single_slot=source_rows == 6,
    )
    return combine_return_tail(workspace, experts, io, senders, tails, [records], shared, out)
