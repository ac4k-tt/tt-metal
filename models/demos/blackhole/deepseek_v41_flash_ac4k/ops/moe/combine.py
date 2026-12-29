# SPDX-License-Identifier: Apache-2.0
"""Adapt EP4 shared expert metadata to the stock per-column combine layout."""


def lane_metadata(counts, offsets, experts_per_chip):
    import ttnn

    # TT's untilizer indexes (tp_rank * 4 + ep_rank) * experts_per_chip.
    # EP4 has the same 384 experts on each TP lane, with different weight slices.
    # Replicate only the tiny metadata pages. Each lane's offsets remain relative
    # to its own payload. No expert weights, activations or IDs are remapped.
    groups, lanes = counts.device().shape
    if (groups, lanes) != (4, 8) or tuple(counts.shape) != tuple(offsets.shape):
        raise ValueError("EP4 combine expects equal count and offset shapes on a DP4 x TP8 mesh")
    if counts.shape[-1] != groups * experts_per_chip:
        raise ValueError("Expected one counter per EP4 expert on each TP lane")
    return tuple(ttnn.concat([page] * lanes, dim=-1) for page in (counts, offsets))
