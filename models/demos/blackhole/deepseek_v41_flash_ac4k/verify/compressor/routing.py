# SPDX-License-Identifier: Apache-2.0
"""Static bindings for Compressor, Attention and Indexer during construction of one Verify graph."""

SOURCES = (2, 8, 14, 20)
INDEX_LAYERS = (*SOURCES, 24, 28, 32, 36)


def rectangles(group):
    """Cover the exact supplied coordinates, without crossing physical holes."""
    spans = []
    for x, y in sorted(set(group), key=lambda a: a[::-1]):
        if spans and spans[-1][1] == y and (x == spans[-1][2] + 1):
            spans[-1][2] = x
        else:
            spans.append([x, y, x, y])
    rects = []
    for x, y, right, _ in spans:
        for r in rects:
            if r[0] == x and r[2] == right and (r[3] == y - 1):
                r[3] = y
                break
        else:
            rects.append([x, y, right, y])
    return rects
