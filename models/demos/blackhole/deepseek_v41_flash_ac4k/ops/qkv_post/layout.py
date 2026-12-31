# SPDX-License-Identifier: Apache-2.0
"""Static TP8 column assignments. No device-side repacking on K changes."""

INDEX_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
WQB_PAGE = 1088
PROJECTION_COLUMNS = (1, 2, 3, 4, 7, 8, 9, 10)


def pipeline_worker(bank, lane):
    """Worker 8*h+s owns strip s. Lane 8 takes the second RoPE tile."""
    if lane == 8:
        return 64 + bank
    first = (7, 0, 7, 3, 6, 1, 6, 4)
    return 8 * bank + (lane - first[bank] - 1) % 8


NO_QUERY = 32
PROJECT, IDLE, NORMALIZE_Q, NORMALIZE_KV = range(4)


def assignment(rows):
    """The first two KV rows also relay qr outside their destination rectangles."""
    if rows not in (6, 12, 24):
        raise ValueError("expected 6, 12 or 24 physical rows")
    senders = [(5, 8), (11, 8)]
    jobs = {}
    for bank, x in enumerate(PROJECTION_COLUMNS):
        for lane in range(9):
            worker = pipeline_worker(bank, lane)
            jobs[x, lane] = (worker, PROJECT, NO_QUERY)
    other = sorted({(x, y) for x in range(12) for y in range(10)} - set(jobs) - set(senders))
    coords = senders + other
    coords[:2], coords[rows : rows + 2] = (coords[rows : rows + 2], coords[:2])
    for i, (x, y) in enumerate(coords):
        role = NORMALIZE_Q if i < rows else NORMALIZE_KV if i < 2 * rows else IDLE
        jobs[x, y] = (i % rows, role, NO_QUERY)
    return (jobs, senders)
