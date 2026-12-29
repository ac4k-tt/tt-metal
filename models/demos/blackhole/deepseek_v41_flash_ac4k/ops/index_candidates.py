# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-query candidate blocks shared by the 1017 sparse attention indexers."""

import math

import ttnn


def _row_major(tensor):
    return ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT)


def _tile(tensor):
    return ttnn.to_layout(tensor, ttnn.TILE_LAYOUT)


def _columns(width, device):
    return ttnn.reshape(ttnn.operations.moreh.arange(0, width, 1, device, dtype=ttnn.float32), [1, 1, 1, width])


def _rows(tensor, first, end):
    return ttnn.slice(tensor, [0, 0, first, 0], [1, 1, end, int(tensor.shape[-1])])


def _columns_slice(tensor, start, end):
    return ttnn.slice(tensor, [0, 0, 0, start], [1, 1, int(tensor.shape[-2]), end])


def _block_mask(scores, newest_block, entries_per_column, count, mesh_config, ccl):
    rows, width = int(scores.shape[-2]), int(scores.shape[-1])
    blocks = width // entries_per_column
    if entries_per_column == 1:
        maxima = scores
    else:
        # RM reshape stages one input row in L1. Split wide rows at block boundaries.
        raw = _row_major(scores)
        parts = []
        for start in range(0, width, 32768):
            end = min(width, start + 32768)
            nblocks = (end - start) // entries_per_column
            piece = raw if end - start == width else _columns_slice(raw, start, end)
            grouped = ttnn.reshape(piece, [1, 1, rows * nblocks, entries_per_column])
            peak = _row_major(ttnn.max(grouped, dim=-1, keepdim=True))
            parts.append(ttnn.reshape(peak, [1, 1, rows, nblocks]))
        maxima = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=3)

    padded = ((blocks + 31) // 32) * 32
    if padded != blocks:
        maxima = ttnn.pad(_row_major(maxima), [(0, 0), (0, 0), (0, 0), (0, padded - blocks)], float("-inf"))
    if mesh_config is not None:
        # The columns own interleaved positions from the same logical block.
        gathered = mesh_config.allgather(_row_major(maxima), ccl, axis=1, dim=1)
        maxima = ttnn.max(_tile(gathered), dim=1, keepdim=True)

    pin = ttnn.eq(_columns(padded, scores.device()), newest_block, dtype=ttnn.bfloat16)
    maxima = ttnn.where(pin, float("inf"), _tile(maxima))
    ids = ttnn.experimental.topk_large_indices(_row_major(maxima), k=count)
    ids = ttnn.reshape(ids, [1, 1, rows, count])
    # A row may have fewer than count visible blocks. Scatter sentinel IDs into a discarded column.
    ids = ttnn.clamp(ttnn.typecast(_tile(ids), ttnn.float32), max=float(padded))
    ids = _row_major(ttnn.typecast(ids, ttnn.uint32))
    zeros = ttnn.pad(_row_major(ttnn.full_like(maxima, 0.0)), [(0, 0), (0, 0), (0, 0), (0, 32)], 0.0)
    ones = _row_major(ttnn.full_like(ttnn.slice(maxima, [0, 0, 0, 0], [1, 1, rows, count]), 1.0))
    bitmap = ttnn.scatter(zeros, 3, ids, ones)
    return ttnn.slice(bitmap, [0, 0, 0, 0], [1, 1, rows, blocks])


def candidate_scores(scores, config, state, slot, newest, *, cols=1, mc=None, ccl=None, valid=None, key_positions=None):
    """Publish the source's per-query bitmap, or exclude blocks outside it from consumer scores.

    newest is the last visible entry in global physical coordinates, one per score row.
    Prefill inputs already carry the per-query causal mask. valid optionally bounds
    initialized slots, in key_positions coordinates (local contiguous slots by default).
    """
    source, size, count = config
    width = int(scores.shape[-1])
    assert size % cols == 0
    entries_per_column = size // cols
    assert width % entries_per_column == 0
    if width // entries_per_column <= count:
        return scores

    shape = list(scores.shape)
    rows = math.prod(shape[:-1])
    raw = ttnn.reshape(scores, [1, 1, rows, width])
    masks = [] if source else state[slot]
    if source:
        newest_block = ttnn.floor(ttnn.multiply(newest, 1.0 / size))
    if valid is not None and key_positions is None:
        key_positions = _columns(width, scores.device())
    if mc is not None and entries_per_column == 1:
        # TP8 gathers [1, cols, queries, width] before a tiled max over cols.
        # Even one query occupies a 32-row tile there. Fill it in one collective.
        batch = 32
    else:
        # Reshaping multiple entries per block also creates temporaries for the local max.
        batch = max(1, min(32, (1 << 20) // (width * cols)))
    result = None
    for chunk, lo in enumerate(range(0, rows, batch)):
        hi = min(lo + batch, rows)
        sc = _tile(_rows(raw, lo, hi))
        if valid is not None:
            limit = valid if int(valid.shape[-2]) == 1 else _rows(valid, lo, hi)
            sc = ttnn.where(ttnn.lt(key_positions, limit, dtype=ttnn.bfloat16), sc, float("-inf"))
        if source:
            masks.append(_block_mask(sc, _rows(newest_block, lo, hi), entries_per_column, count, mc, ccl))
        else:
            keep = masks[chunk]
            # The replicated layout also needs a bounded RM row when expanding each block bit.
            step = 32768 if entries_per_column != 1 else width
            for start in range(0, width, step):
                end = min(start + step, width)
                mask = keep
                piece = sc
                if end - start != width:
                    mask = _columns_slice(keep, start // entries_per_column, end // entries_per_column)
                    piece = _columns_slice(sc, start, end)
                if entries_per_column != 1:
                    mask = ttnn.repeat_interleave(mask, entries_per_column, dim=-1)
                selected = _row_major(ttnn.where(_tile(mask), piece, float("-inf")))
                if hi - lo == rows and end - start == width:
                    return ttnn.reshape(selected, shape)
                if result is None:
                    result = ttnn.allocate_tensor_on_device(
                        raw.shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, scores.device(), ttnn.DRAM_MEMORY_CONFIG
                    )
                ttnn.experimental.slice_write(selected, result, [0, 0, lo, start], [1, 1, hi, end], [1, 1, 1, 1])
    if source:
        state[slot] = masks
        return scores
    return ttnn.reshape(result, shape)
