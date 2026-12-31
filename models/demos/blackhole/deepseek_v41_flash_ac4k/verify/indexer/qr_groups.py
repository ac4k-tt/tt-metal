# SPDX-License-Identifier: Apache-2.0
"""Disjoint multicast destinations for projection panels and score inputs."""


def publication_mask(panels, every):
    """Publish completed QR prefixes, including any shorter last batch.

    WiQ may use 20 or 40 panels. QR is read once and re-used by both
    products, with at most ten panels to match the NoC transaction IDs.
    """
    n = min(10, panels)
    return sum(1 << i for i in range(every - 1, n - 1, every)) | 1 << n - 1


def panels(work, noc):
    """Share QR only along a contiguous worker column in multicast coordinates.

    A stalled 2 x 3 panel on Blackhole spanned physical columns 7 and 10.
    Keep each column independent of the progress of the other senders.
    A multicast needs a NoC 0 publisher (weight stream on NoC 1). Without
    one the workers use the existing direct read with zero destinations.
    """
    workers = {noc[p]: (p, side) for p, _, _, side in work}
    result = {}
    for x, lo in sorted(workers):
        if (x, lo - 1) in workers:
            continue
        hi = lo
        while (x, hi + 1) in workers:
            hi += 1
        rows = range(lo, hi + 1)
        publishers = [y for y in rows if workers[x, y][1]]
        if not publishers:
            for y in rows:
                result[workers[x, y][0]] = [1, x, y, x, y, 0]
            continue
        sender = min(publishers, key=lambda y: abs(2 * y - lo - hi))
        for y in rows:
            result[workers[x, y][0]] = [int(y == sender), x, lo, x, hi, hi - lo]
    return result
