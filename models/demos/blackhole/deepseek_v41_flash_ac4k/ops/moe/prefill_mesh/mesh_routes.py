# SPDX-License-Identifier: Apache-2.0
"""Shortest spanning trees on a physical 8-row, 4-column torus."""

from functools import lru_cache

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
PORTS = 8
FAMILIES = 4


def neighbor(i, direction):
    y, x = divmod(i, 4)
    dy, dx = DIRECTIONS[direction]
    return 4 * ((y + dy) % 8) + (x + dx) % 4


def signed(v, size, positive):
    if 2 * v < size or (positive and 2 * v == size):
        return v
    return v - size


def tree(family):
    """Use both dimension orders. A tie for the farthest neighbor goes each way equally often."""
    for dest in range(1, 32):
        row, col = divmod(dest, 4)
        dy = signed(row, 8, family % 2)
        dx = signed(col, 4, family % 2)
        # Walk back from each destination, with the last dimension varying by family.
        if dx and (not dy or family < 2):
            direction = 2 + int(dx > 0)
        else:
            direction = int(dy > 0)
        parent = neighbor(dest, direction ^ 1)
        yield abs(dx) + abs(dy), direction, parent, dest


def origin(rank, disp):
    return 4 * ((rank // 4 - disp // 4) % 8) + (rank % 4 - disp % 4) % 4


@lru_cache(maxsize=1)
def schedule():
    """Send all rows in one family together, parents before their children."""
    # Each command encodes a 3-bit stripe, a 5-bit source displacement
    # and a 5-bit destination displacement relative to this chip.
    ports = [[] for _ in range(PORTS)]
    consumers = [[] for _ in range(2 * FAMILIES)]
    order = sorted(
        (depth, family, direction, parent, dest)
        for family in range(FAMILIES)
        for depth, direction, parent, dest in tree(family)
    )
    for depth, family, direction, parent, dest in order:
        for rail in range(2):
            port = direction * 2 + rail
            group = family * 2 + rail
            ports[port].append(group | parent << 3 | dest << 8)
            if parent:
                consumers[group].append(port | parent << 3)
    return ports, consumers


@lru_cache(maxsize=1)
def reduction():
    """Reverse the same 31 edges. Consecutive children of each node share the input CB."""
    sends = [[] for _ in range(PORTS)]
    nodes = [[] for _ in range(FAMILIES)]
    for family in range(FAMILIES):
        edges = sorted(tree(family), reverse=True)
        order = [child for _, _, _, child in edges] + [0]
        children = {k: [] for k in order}
        for _, axis, parent, child in edges:
            children[parent].append(child)
        incoming = {}
        cursor = 0
        depth = {}
        for idx, node in enumerate(order):
            group = children[node]
            # Add the deepest subtree last to minimize its rounding depth.
            group.sort(key=depth.__getitem__)
            depth[node] = 0
            for j, child in enumerate(group):
                depth[node] = 1 + max(depth[node], depth[child])
                incoming[child] = cursor, j, len(group)
            cursor += len(group)
            port = 8 if not node else 2 * (edges[idx][1] ^ 1)
            nodes[family].append((node, len(group), port))
        assert cursor == 31
        # The receiver posts children in order. Each sender needs the
        # first slot, its sibling index and the parent fan-in to find its slot.
        for i, (_, axis, parent, child) in enumerate(edges):
            start, branch, count = incoming[child]
            for rail in range(2):
                port = 2 * (axis ^ 1) + rail
                group = 2 * family + rail
                sends[port].append(group | (i << 3) | (start << 8) | (branch << 13) | (count << 16))
    for port in sends:
        port.sort(key=lambda code: code & 255)
    return sends, nodes


# DP4 uses exactly the eight roots that a short, single SP4 prompt uses.
# Issue the longest return first. Group zero keeps the last step locally.
DP_GROUPS = (2, 1, 3, 0)
DP_INBOX = 60


@lru_cache(maxsize=128)
def _inbox(rank, family):
    """Translate the original child ranges into this chip's four copies of each retained node."""
    slots = {}
    cursor = 0
    for node, count, _ in reduction()[1][family]:
        if origin(rank, node) < 8:
            slots[node] = cursor
            cursor += len(DP_GROUPS) * count
    assert len(slots) == 8 and cursor <= DP_INBOX
    return slots


@lru_cache(maxsize=64)
def fixed_reduction(rank, return_dirs=()):
    """Return the send commands and worker steps of a DP4 chip.

    Each 256-token prompt must see the same local products, tree and sibling
    order as SP4 positions 0..255. Only the source index into the expert
    records and the final destination depend on the DP group.
    """
    if rank < 8 and return_dirs not in ((1, 0, 0), (1, 1, 0)):
        raise ValueError("Expected shortest vertical routes to DP groups 1, 2, 3")
    original, orders = reduction()
    queues = [[] for _ in range(PORTS)]
    steps = [[] for _ in range(FAMILIES)]
    for family, order in enumerate(orders):
        for i, (node, count, port) in enumerate(order):
            anchor = origin(rank, node)
            if anchor >= 8:
                continue
            if node:
                # Both rails use the same branch number in the SP4 tree.
                key = (i << 3) | (2 * family)
                command = next(c for c in original[port] if c & 255 == key)
                branch, degree = (command >> 13) & 7, command >> 16
                peer = neighbor(rank, port // 2)
                parent = neighbor(node, port // 2)
                base = _inbox(peer, family)[parent] + branch
            for j, group in enumerate(DP_GROUPS):
                step = len(steps[family])
                if node:
                    send, slot = port, base + j * degree
                    assert slot < DP_INBOX
                elif group:
                    # Slots 61..63 identify completed rows, routed to CB9.
                    send, slot = 2 * return_dirs[group - 1], DP_INBOX + group
                else:
                    send = PORTS
                steps[family].append((anchor + 8 * group, count, send))
                if send == PORTS:
                    continue
                for rail in range(2):
                    stripe = 2 * family + rail
                    # Local steps are compressed independently on each chip.
                    # Sort by the original global step: all child transfers
                    # precede their parents, including across port queues.
                    code = stripe | (step << 3) | (slot << 8)
                    queues[send + rail].append((i, j, stripe, code))
        assert len(steps[family]) == 32
    sends = [[entry[-1] for entry in sorted(queue)] for queue in queues]
    return sends, steps


def packed_commands(commands):
    """The fixed-origin lane needs just 3 stripe, 5 step and 6 slot bits."""
    return [a | b << 16 for a, b in zip(commands[::2], commands[1::2] + [0])]
