# SPDX-License-Identifier: Apache-2.0
"""Lookup, physical residuals, rotary pairs and the first QKV in one program."""

from typing import NamedTuple

import torch

from ...config import residual_rows, verify_rows

STEPS = 6


def verify_slots(max_num_seqs):
    """The service fixes its DP4 capacity once at startup."""
    return verify_rows(max_num_seqs) // STEPS


def _slot_inputs(ctrl, tokens, positions, active_mask, n_valid):
    if ctrl.ndim != 2 or ctrl.shape[1] < 32 or ctrl.dtype != torch.int32 or ctrl.device.type != "cpu":
        raise ValueError("expected CPU int32 controls with at least 32 words per row")
    if tokens.ndim != 3 or tokens.shape[1] not in (1, 2, 4):
        raise ValueError("expected one, two or four slots per group")
    slots = tokens.shape[1]
    capacity = slots * STEPS
    groups = ctrl.shape[0] // capacity
    shape = (groups, slots, STEPS)
    if (
        not groups
        or len(ctrl) != groups * capacity
        or tuple(tokens.shape) != shape
        or tuple(positions.shape) != shape
        or tuple(n_valid.shape) != shape[:2]
        or tuple(active_mask.shape) not in ((groups,), shape[:2])
    ):
        raise ValueError("inconsistent Verify slot capacity")
    if tuple(active_mask.shape) == shape[:2]:
        if active_mask.device.type != "cpu" or not ((active_mask == 0) | (active_mask == 1)).all():
            raise ValueError("expected binary slot mask")
        active_mask = (active_mask.long() << torch.arange(slots)).sum(1)
    if any(
        x.dtype not in (torch.int32, torch.int64) or x.device.type != "cpu"
        for x in (tokens, positions, active_mask, n_valid)
    ):
        raise ValueError("Verify inputs must be CPU integers")
    if ((active_mask < 0) | (active_mask >= (1 << slots))).any() or ((n_valid < 0) | (n_valid > STEPS)).any():
        raise ValueError("invalid slot mask or row count")
    active = ((active_mask[:, None] >> torch.arange(slots)) & 1).bool()
    counts = torch.where(active, n_valid, 0)
    valid = torch.arange(STEPS) < counts[..., None]
    ids, pos = tokens[valid], positions[valid]
    if ((ids < 0) | (ids >= 129280) | (pos < 0) | (pos > 0x7FFFFFFF)).any():
        raise ValueError("invalid active token or position")
    # A request may advance, rewind or reuse a slot between replays. Inside
    # a block the window must cover all positions and ratio-2 predecessors.
    lo = positions.masked_fill(~valid, 0x7FFFFFFF).amin(-1)
    hi = positions.masked_fill(~valid, -1).amax(-1)
    if (hi - (lo - 1).clamp_min(0) >= 128).any():
        raise ValueError("one Verify slot must fit one 128-position window")
    return ctrl.view(groups, capacity, -1), active_mask, counts, valid, ids, pos


def write_slot_control(ctrl, tokens, positions, active_mask, n_valid):
    """Fill two pages of the persistent VerifyL0 control. No host row permutation.

    tokens, positions: [groups,U,6]. Mask: [groups] bits or [groups,U].
    Inactive slots may contain stale counts, IDs and positions. The device
    masks them before lookup. Leave the other control rows untouched.
    """
    buf, mask, counts, *_ = _slot_inputs(ctrl, tokens, positions, active_mask, n_valid)
    if buf.shape[-1] != 32:
        raise ValueError("VerifyL0 needs exactly 32 words per control row")
    pack_slot_pages(buf.numpy(), mask.numpy(), counts.numpy(), n_valid.numpy(), tokens.numpy(), positions.numpy())


def pack_slot_pages(buf, mask, counts, n_valid, tokens, positions):
    """Write the validated slot layout. Masked rows may keep stale n_valid values."""
    _, capacity, _ = buf.shape
    buf[:, 1, 2] = mask
    # Downstream kernels can translate (slot, step) directly to the compact
    # row using the upper bits. VerifyL0 independently decodes the mask and low
    # byte on device, including when a masked slot retains an old length.
    ends = counts.cumsum(1)
    buf[:, 1, 3] = ends[:, -1]
    buf[:, 1, 4 : 4 + counts.shape[1]] = ((ends - counts) << 8) | n_valid
    buf[:, 1, 8 : 8 + capacity] = tokens.reshape(len(buf), capacity)
    buf[:, 2, 8 : 8 + capacity] = positions.reshape(len(buf), capacity)


def coefficients(embedding, fn, scale, base, chunk=512):
    """The 1214 checkpoint's own FP32 projection and split, evaluated at startup."""
    import torch
    from models.demos.blackhole.deepseek_v41_flash.reference.ref_kernels import (
        hc_split_sinkhorn,
    )

    if (
        tuple(embedding.shape) != (129280, 5120)
        or embedding.dtype != torch.bfloat16
        or tuple(fn.shape) != (24, 20480)
        or any(v.dtype != torch.float32 for v in (fn, scale, base))
    ):
        raise ValueError("requires complete BF16 vocabulary and FP32 layer-0 mHC parameters")
    result = torch.empty((len(embedding), 24), dtype=torch.float32)
    for start in range(0, len(embedding), chunk):
        x = embedding[start : start + chunk].float().repeat(1, 4)
        projection = torch.nn.functional.linear(x, fn) * torch.rsqrt(x.square().mean(-1, True) + 1e-20)
        pre, post, comb = hc_split_sinkhorn(projection.unsqueeze(0), scale, base, 4, 20, 1e-6)
        result[start : start + len(x)] = torch.cat((pre[0], post[0], comb[0].flatten(1)), -1)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite L0 table")
    return result


class AttentionInputs(NamedTuple):
    x: object
    post: object
    comb: object
    pre: object
    cos: object
    neg_sin: object


class VerifyL0Output(NamedTuple):
    qa_k0: object
    attn_output: AttentionInputs
    rope: dict


class VerifyL0:
    def __init__(self, rope, table, gamma, inverse, coeff, qkv_weight):
        import ttnn

        from .front import Role, groups
        from .program import _merged_set

        if (
            tuple(table.shape) != (129280, 5120)
            or table.dtype != ttnn.bfloat16
            or table.layout != ttnn.ROW_MAJOR_LAYOUT
            or table.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("Verify L0 requires a replicated row-interleaved BF16 table")
        self.rope, self.table, self.gamma, self.inverse, self.consts = rope, table, gamma, inverse, coeff
        self.qkv_weight = qkv_weight
        t = rope.T
        self.workers = groups(t, rope.cores)
        self.consumer_controls = None

        def alloc(shape, *, tiled=False, dram=False):
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape),
                ttnn.float32 if tiled else ttnn.bfloat16,
                ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
                rope.md,
                ttnn.DRAM_MEMORY_CONFIG if dram else ttnn.L1_MEMORY_CONFIG,
            )

        self.row_map = ttnn.allocate_tensor_on_device(
            ttnn.Shape([t]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, rope.md, ttnn.L1_MEMORY_CONFIG
        )
        grid = _merged_set(self.workers[Role.QKV])
        shard = ttnn.ShardSpec(grid, [32, 32], ttnn.ShardOrientation.ROW_MAJOR)
        cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard)
        self.output = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, t, 1792]), ttnn.bfloat16, ttnn.TILE_LAYOUT, rope.md, cfg
        )
        r = residual_rows(t)
        tail = AttentionInputs(
            alloc([r, 5120]),
            alloc([r, 1, 4, 1], tiled=True),
            alloc([r, 1, 4, 4], tiled=True),
            alloc([r, 1, 1, 4], tiled=True, dram=True),
            alloc([t, 32]),
            alloc([t, 32]),
        )
        states = {r: dict(st, pos=rope.pos) for r, st in rope.states.items()}
        # L2 onwards uses the compressed frequency at each physical position,
        # including the layers whose compressor emits one key per two tokens.
        states[1].update(cos=alloc([t, 32]), neg_sin=alloc([t, 32]))
        self.outputs = VerifyL0Output(self.output, tail, states)

    def forward(self, ctrl):
        from .front import launch

        launch(self, ctrl)
        return self.outputs
