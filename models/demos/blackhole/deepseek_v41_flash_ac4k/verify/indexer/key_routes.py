# SPDX-License-Identifier: Apache-2.0
"""Assign Blackhole key reads to NoCs per DRAM bank and destination."""

from functools import lru_cache


def key_releases(targets, readers=32):
    """Give each scorer one physical WiQ reader in lane-major order."""
    packed = []
    for x, y in targets:
        packed.append(x << 8 | y)
    width = (len(packed) + readers - 1) // readers
    groups = (packed[i::readers] for i in range(readers))
    return [[len(group), *group, *[0] * (width - len(group))] for group in groups]


def reducer_rows(available, workers):
    """Select disjoint same-row triples with a central gate receiver."""
    if workers <= 0 or workers % 2 or len(set(available)) != len(available):
        raise ValueError("expected pairs of distinct producers")
    grid = sorted(available, key=lambda p: (p[1], p[0]))

    @lru_cache(maxsize=None)
    def choose(i, need):
        if not need:
            return (0, ())
        if len(grid) - i < 3 * need:
            return None
        best = choose(i + 1, need)
        a, b, c = grid[i : i + 3]
        if a[1] == c[1]:
            rest = choose(i + 3, need - 1)
            if rest is not None:
                cost = (b[0] - a[0]) ** 2 + (c[0] - b[0]) ** 2
                take = (cost + rest[0], (a, b, c) + rest[1])
                if best is None or take[0] <= best[0]:
                    best = take
        return best

    solution = choose(0, workers // 2)
    if solution is None:
        raise ValueError("not enough rows for reducer placement")
    front = solution[1]
    used = set(front)
    return list(front) + [p for p in available if p not in used]


def local_groups(available, workers, extra, rows):
    """Reserve complete triplets for L20. Reassign only the spill triplets to its block pool."""
    total = workers + extra
    span = total // 2 * 3
    if workers < 2 or workers % 2 or extra < 0 or extra % 2 or (rows < 1) or (span + rows + 2 > len(available)):
        raise ValueError("insufficient workers for paired producers, rankers and links")
    ordered = reducer_rows(available, total)
    active = [p for i, p in enumerate(ordered[:span]) if i % 3 != 1]
    receivers = ordered[1:span:3]
    rank = ordered[span : span + rows]
    free = ordered[span + rows :] + ordered[3 * workers // 2 : span]
    return (active, receivers, rank, free)


def local_sides(work, reducers):
    """NCRISC reads on the NoC opposite the short BRISC row write."""
    if not reducers or len(work) != 2 * len(reducers):
        raise ValueError("a local reducer needs two senders")
    for i, (x, y) in enumerate(reducers):
        (a, r), (b, s) = work[2 * i : 2 * i + 2]
        if r != y or s != y or not a < x < b:
            raise ValueError("local QK senders must straddle their reducer")
    return (1, 0) * len(reducers)
