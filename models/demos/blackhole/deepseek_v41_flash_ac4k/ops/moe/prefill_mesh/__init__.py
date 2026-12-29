# SPDX-License-Identifier: Apache-2.0
"""SP4×TP8 Prefill using the resident EP4×ETP8 Decode weights."""

import ttnn

from ....prefill.unified_moe import get_shared
from ..prefill_experts import _validate_weights
from . import second, side
from .mesh_scatter import mesh_dispatch, topology as topology
from .mesh_sum import mesh_reduce
from .row_ffn import row_experts


def project(um, gate, h, vl, shared, *, fixed_origin=False, limits=None):
    """Each chip owns 32 or 160 rows and 96 slices of 288 hidden channels."""
    n = int(h.shape[2])
    if fixed_origin and n != 32:
        raise ValueError("Fixed-origin DP4 reduction requires 32 rows per chip")
    if limits is not None:
        table, word = limits
        if (
            fixed_origin
            or table.dtype != ttnn.uint32
            or table.layout != ttnn.ROW_MAJOR_LAYOUT
            or table.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or table.shape[-1] < 16
            or not 0 <= word < 16
        ):
            raise ValueError("Expected a replicated SP chunk-length control word on DRAM page zero")
    gate_up, down_weight = um.gate_projs[0], um.down_projs[0]
    _validate_weights(gate_up, down_weight, splitk_down4=True)
    side_inputs = side.workspace(shared, h)
    scores, ids = gate._forward_fused(h, grid=(n // 32, 12), vl=vl)
    x = ttnn.to_memory_config(h, ttnn.DRAM_MEMORY_CONFIG)
    # Reuse the per-lane expert id map and capacity owned by P.
    sh = get_shared(um.md, n * 8, ep4=True)
    parts = mesh_dispatch(x, ids, scores, sh.max_buf, side_inputs, limits=limits)
    del x, ids, scores
    y = row_experts(parts, sh, gate_up, down_weight)
    records = parts[-1]
    ttnn.deallocate(parts[0])
    del parts
    active = side_inputs[2]
    if hasattr(shared, "other_w2"):
        down = second.plan(active, shared.w2, other=shared.other_w2, column=shared.column)
    else:
        down = second.plan(active, shared.w2)
    return mesh_reduce((y, records), down, fixed_origin=fixed_origin, limits=limits), down[2]
