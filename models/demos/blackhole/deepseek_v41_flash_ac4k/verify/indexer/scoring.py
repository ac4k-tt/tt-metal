# SPDX-License-Identifier: Apache-2.0
"""Indexer score, with strided key blocks and runtime slot extents."""

import ttnn

from . import reduction
from .projection import core_set, dm, kernel


def grid(md):
    g = md.compute_with_storage_grid_size()
    return [(x, y) for y in range(g.y) for x in range(g.x)]


def descriptors(work, ctrl, q, gate, key, ratio, reducers, consumers, flags, copies, mask):
    from .key_routes import local_sides

    u, w = (ctrl.shape[0], key.shape[-2])
    if key.dtype != ttnn.bfloat8_b or key.layout != ttnn.TILE_LAYOUT or w % 32 or (ratio not in (1, 2)):
        raise ValueError("need 32-aligned BFP8_B keys with r=1 or 2")
    count = (len(work) + u - 1) // u
    rt = [ttnn.RuntimeArgs() for _ in range(2)]

    def args(*tensors):
        return [
            w,
            4,
            count,
            ratio,
            *(a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()),
        ]

    common = [0, 0, flags.buffer_address()]
    defines = []
    if mask is not None:
        if ratio != 1:
            raise ValueError("candidate filtering requires r=1 and a local ranker")
        defines.append(("USE_BLOCKS", "1"))
        common.append(mask.buffer_address())
    defines.append(("BALANCE_SLOTS", str(u)))
    if mask is None:
        common.append(0)
    for cx, cy in consumers:
        xy = key.device().worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        common.append(256 * xy.x + xy.y)
    routes = local_sides(work, reducers)
    for i, (x, y) in enumerate(work):
        user, lane = divmod(i, count)
        rt[routes[i]][x][y] = [user, lane]
    if key.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        raise ValueError("burst reads require interleaved DRAM keys")
    reader_defines = [("BALANCE_SLOTS", str(u))]
    if len(work) % u:
        reader_defines.append(("SCORE_WORKERS", str(len(work))))
    reader_defines.extend(
        [
            ("BULK_KEYS", "4"),
            ("WRITER_QUERY", "1"),
            ("NOTIFY_GATE_COPY", "1"),
            ("DENSE_SCORES", "1"),
            ("STREAM_QUERY", "1"),
            ("PRIME_QUERY", "1"),
            ("QUERY_ROWS", "1"),
        ]
    )
    defines.append(("DENSE_SCORES", "1"))
    read_common = [
        q.buffer_address(),
        key.buffer_address(),
        gate.buffer_address(),
        ctrl.buffer_address(),
        0,
        copies.buffer_address(),
    ]

    readers = []
    for side in range(2):
        assign = core_set([p for i, p in enumerate(work) if routes[i] == side])
        readers.append(
            kernel(
                "score_read.cpp",
                assign,
                dm(1, side),
                args(q, key, gate, ctrl),
                rt[side],
                read_common,
                reader_defines,
            )
        )
    return reduction.descriptors(
        key.device(), work, reducers, routes, readers, args(), common, defines, mask, q, copies
    )
