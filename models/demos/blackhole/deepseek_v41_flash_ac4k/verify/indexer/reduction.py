# SPDX-License-Identifier: Apache-2.0
"""Keep QK in one HiFi4 configuration and reduce completed BF16 pages on adjacent cores."""

import ttnn

from .projection import cb, core_set, dm, kernel, math_config


def short_tiles(cores, index, count):
    layout = ttnn.CBFormatDescriptor(
        buffer_index=index, data_format=ttnn.bfloat16, page_size=512, tile=ttnn.TileDescriptor(ttnn.Tile([8, 32]))
    )
    return ttnn.CBDescriptor(total_size=count * 512, core_ranges=cores, format_descriptors=[layout])


def descriptors(md, workers, reducers, routes, readers, write_args, common, defines, mask, q, copies):
    count = len(workers) // len(reducers)
    if count not in (2, 3, 4) or count * len(reducers) != len(workers) or set(workers) & set(reducers):
        raise ValueError("a gate worker must own two, three or four complete QK lanes")
    receivers = reducers
    producers, targets = (core_set(workers), core_set(receivers))
    both = core_set(workers + receivers)
    cbs = [
        cb(both, 5, 1, 256, ttnn.uint32),
        short_tiles(both, 2, count * 6),
        cb(targets, 14, 2 * count * 24, 2048, ttnn.bfloat16),
        cb(producers, 14, 1, 2048, ttnn.bfloat16),
        cb(producers, 0, 24, 2048, ttnn.bfloat16),
        cb(producers, 1, 16 * 4, 1088, ttnn.bfloat8_b),
        cb(producers, 3, 1, 2048, ttnn.bfloat16),
        cb(producers, 4, 24, 2048, ttnn.bfloat16),
        short_tiles(targets, 16, 16),
    ]
    if mask is not None:
        cbs.append(cb(targets, 7, 1, 192, ttnn.uint32))
    senders = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
    gather = ttnn.RuntimeArgs()

    def xy(p):
        c = md.worker_core_from_logical_core(ttnn.CoreCoord(*p))
        return (c.x, c.y)

    for index, t in enumerate(reducers):
        group = []
        for p in range(count):
            i = index * count + p
            x, y = workers[i]
            senders[routes[i]][x][y] = [*xy(t), p]
            a, b = xy((x, y))
            group.append(a * 256 + b)
        gather[t[0]][t[1]] = group
    qk_flags = [("QK_RELEASE", "1"), ("RESIDENT_SCORE", "1"), ("ADVANCE_DST", "1")]
    gate_flags = [("UNPACK_GATE", "1")]
    gate_flags.append(("GATE_SOURCES", str(count)))
    sender_flags = [
        ("WRITER_QUERY", "1"),
        ("WRITER_GATE", "2"),
        ("WAIT_QUERY", "1"),
        ("ASYNC_GATE", "1"),
        ("NOTIFY_GATE_COPY", "1"),
        ("STREAM_QUERY", "1"),
        ("PRIME_QUERY", "1"),
        ("QUERY_ROWS", "1"),
    ]
    qk_flags.extend([("PRIME_QUERY", "1"), ("QUERY_ROWS", "1")])
    query_args = ttnn.TensorAccessorArgs(q).get_compile_time_args()
    sender_common = [0, q.buffer_address(), copies.buffer_address()]
    kernels = [*readers, kernel("qk_mm.cpp", producers, math_config(), [], ttnn.RuntimeArgs(), defines=qk_flags)]
    for side in range(2):
        group = core_set([p for i, p in enumerate(workers) if routes[i] == side])
        kernels.append(
            kernel(
                "qk_send.cpp", group, dm(0, 1 - side), [count, *query_args], senders[side], sender_common, sender_flags
            )
        )
    kernels.extend(
        [
            kernel("reduction_read.cpp", targets, dm(1, 0), [count], gather, [0]),
            kernel(
                "reduction_mm.cpp",
                targets,
                math_config(),
                [count],
                ttnn.RuntimeArgs(),
                defines=gate_flags,
            ),
            kernel(
                "score_write.cpp",
                targets,
                dm(0, 1),
                write_args,
                ttnn.RuntimeArgs(),
                common,
                [*defines, ("GATE_SOURCES", str(count))],
            ),
        ]
    )
    return (kernels, cbs)
