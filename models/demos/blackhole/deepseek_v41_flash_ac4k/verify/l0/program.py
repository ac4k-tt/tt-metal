# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TTNN descriptor helpers shared by the L0 workers."""

import struct
from pathlib import Path

import ttnn

KERNELS = Path(__file__).resolve().with_name("kernels")


def _cb(core_set, idx, pages, page, dt):
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
    )


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _merged_set(cores):
    """CoreRangeSet of the logical cores, merged into as few rectangles as possible (consecutive cores of a row -> one range, equal row spans of consecutive rows -> one rectangle):
    the dispatcher writes the program's CB / semaphore / kernel configuration once per range"""
    rows = {}
    for cx, cy in sorted(set(cores), key=lambda c: (c[1], c[0])):
        spans = rows.setdefault(cy, [])
        if spans and spans[-1][1] == cx - 1:
            spans[-1][1] = cx
        else:
            spans.append([cx, cx])
    rects = []  # (x0, x1, y0, y1)
    for cy in sorted(rows):
        for x0, x1 in rows[cy]:
            for r in rects:
                if r[0] == x0 and r[1] == x1 and r[3] == cy - 1:
                    r[3] = cy
                    break
            else:
                rects.append([x0, x1, cy, cy])
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, x1, y0, y1 in rects]
    )
