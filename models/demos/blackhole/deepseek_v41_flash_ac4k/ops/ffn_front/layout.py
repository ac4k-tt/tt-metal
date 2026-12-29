# SPDX-License-Identifier: Apache-2.0
"""DRAM bank and page addresses for the FFNFront projection.

Each weight shard spans six consecutive tiles on one bank, 24 KiB in
total. Lane 0 and lane 1 write disjoint halves of the 12-tile L1 image.
"""

WEIGHT_BANKS = ((1, 3, 2, 0), (0, 2, 3, 1))


def weight_segment(rank, lane):
    """Return bank, source slot, L1 slot, number of 24 KiB slots and virtual channel."""
    row, half_row = divmod(rank, 10)
    side, col = divmod(half_row, 5)
    bank = WEIGHT_BANKS[lane][row] + 4 * side
    vc = (bank + col + lane) % 4
    return (bank, 5 * lane + col, lane, 1, vc)


BANKS = tuple((weight_segment(r, 0), weight_segment(r, 1)) for r in range(40))


def weight_args(rank, lane):
    bank, offset, target, count, vc = BANKS[rank][lane]
    return [bank + offset * 6 * 8, target * 6 * 4096, count, vc]
