# SPDX-License-Identifier: Apache-2.0
"""Static selector ownership, per-chip capacity and TP8 multicast geometry."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Extent:
    capacity: int
    groups: int
    stripe: int
    stores: int
    mask_bytes: int


def control_bytes(users):
    # CB9 starts with one aligned control record per user. Selection then
    # reuses words 16..31 for presort headers and merge coordination.
    # The L20 sorter also needs a count and up to 22 job descriptors.
    return max(128, 64 * users)


def extent(rows, width):
    if rows not in (6, 12, 24) or width < 512 or width % 32 or (width > 131104):
        raise ValueError("expected 6, 12 or 24 rows, W in [512,131104] and 32 aligned")
    actual = min(width, 131072)
    cap = (actual + 2047) // 2048 * 2048
    stripe = min(16384, cap)
    return Extent(cap, (rows + 7) // 8, stripe, (cap + stripe - 1) // stripe, (actual + 511) // 512 * 64)


def block_planes(mask):
    """Physical outgoing link for each (source rank, logical row parity) on L20."""
    return tuple(tuple(parity ^ mask >> src & 1 for parity in (0, 1)) for src in range(8))


def rectangles(nodes, shapes):
    """Encode only an exact rectangle in fabric coordinates, never an enclosing superset."""
    mids = {int(n.mesh_id) for n in nodes}
    if len(mids) != 1 or len(nodes) != 8:
        raise ValueError("a multicast requires eight peers on one fabric mesh")
    height, width = shapes[next(iter(mids))]
    coords = [divmod(int(n.chip_id), width) for n in nodes]
    rows, columns = zip(*coords)
    top, bottom, left, right = min(rows), max(rows), min(columns), max(columns)
    if top < 0 or bottom >= height or len(set(coords)) != 8 or (bottom - top + 1) * (right - left + 1) != 8:
        raise ValueError("fabric peers must cover exactly one rectangle")
    return [right - x | (x - left) << 8 | (y - top) << 16 | (bottom - y) << 24 for y, x in coords]
