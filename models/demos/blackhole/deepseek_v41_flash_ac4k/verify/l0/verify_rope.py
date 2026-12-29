# SPDX-License-Identifier: Apache-2.0
"""Per-runner Verify RoPE state. All mutable buffers have trace-stable addresses."""

import torch
import ttnn

from .program import _acc


def inverse_frequencies(args):
    """Checkpoint FP32 frequencies for plain and YaRN RoPE. No position dimension."""
    import math

    dim = args.rope_head_dim
    if dim != 64:
        raise ValueError("Verify RoPE expects 32 adjacent pairs")
    exponent = torch.arange(0, dim, 2, dtype=torch.float32) / dim
    window = 1.0 / (args.rope_theta**exponent)
    theta = args.compress_rope_theta
    compressed = 1.0 / (theta**exponent)
    if args.original_seq_len > 0:

        def correction(beta):
            return dim * math.log(args.original_seq_len / (beta * 2 * math.pi)) / (2 * math.log(theta))

        low = max(math.floor(correction(args.beta_fast)), 0)
        high = min(math.ceil(correction(args.beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        compressed = compressed / args.rope_factor * (1 - smooth) + compressed * smooth
    return torch.stack((window, compressed))


def upload(md, x, layout=ttnn.ROW_MAJOR_LAYOUT):
    dtype = ttnn.int32 if x.dtype == torch.int32 else ttnn.bfloat16
    data = x if dtype == ttnn.int32 else x.bfloat16()
    host = ttnn.from_torch(data.contiguous(), dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
    return ttnn.to_device(host, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class VerifyRopeCache:
    """Window and compressed positions each use [slot, relative position, 32 adjacent (cos, sin) pairs].

    Each L1 pairs page is a BF16 [32,2] vector flattened to 64 columns.
    State 0 uses window frequencies. States 1 and 2 share compressed
    frequencies. For group rotation, state 1 reuses the current pairs and
    state 2 uses group_index (see kernels/rope_pairs.h). Only active packed
    rows can be consumed. Finish consumption before the next replay.

    A runner owns its buffers. A batch may reorder users: the coefficients are pure
    functions of position, so reuse at the same position also works across requests.
    """

    def __init__(self, md, users, limit, *, config, cores=16):
        if users not in (1, 2, 4) or cores not in (8, 16):
            raise ValueError("expected 1, 2 or 4 Verify slots and 8 or 16 RoPE workers")
        if not 128 <= limit <= (1 << 20) + 64:
            raise ValueError("expected a Verify length between 128 and the 1M model context + 64")

        self.md, self.T, self.limit, self.cores = md, users * 6, limit, cores
        self.frequency_bits = inverse_frequencies(config).view(torch.int32).flatten().tolist()
        self.cache = [upload(md, torch.zeros(users, 128, 64)) for _ in range(2)]
        self.base = upload(md, torch.full((users,), -1, dtype=torch.int32))
        self._allocate_outputs(self.T)

    def _allocate_outputs(self, t):
        md = self.md

        def allocate(shape, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory=ttnn.L1_MEMORY_CONFIG):
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, memory)

        # One physical 128-byte page per BF16 [32,2] pair vector. Keep the
        # two inner dimensions flattened to avoid 32 padded four-byte pages.
        def pairs(rows):
            return allocate([rows, 64], ttnn.bfloat16, memory=ttnn.L1_MEMORY_CONFIG)

        def meta():
            return dict(
                ent=allocate([t], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                valid=allocate([1, 1, 1, 1], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                nvalid=allocate([t, 1, 1, 1], ttnn.float32, ttnn.TILE_LAYOUT),
            )

        window, compressed, prefix = pairs(t), pairs(t), pairs(t // 6)
        group_index = allocate([t], ttnn.int32, memory=ttnn.L1_MEMORY_CONFIG)
        m, n = meta(), meta()
        self.tokens = allocate([t, 1], ttnn.uint32)
        # Ratio-one entry indices are the absolute positions, padding included.
        # Share their L1 allocation with both consumers of the dense row map.
        self.pos = m["ent"]
        self.outputs = [window, compressed, prefix, group_index, *m.values(), *n.values(), self.tokens]
        # For ratio 1 the group angle is the current pair vector. Ratio 2
        # uses the selector in rope_pairs.h, including a DRAM fallback only
        # when positions skip within a slot. No new tensors during replay.
        self.states = {
            0: dict(pairs=window),
            1: dict(pairs=compressed, **m),
            2: dict(pairs=compressed, prefix=prefix, group_index=group_index, cache=self.cache[1], **n),
        }

    def bindings(self, ctrl, coords, row_map):
        if (
            ctrl.shape[0] != self.T
            or len(ctrl.shape) != 2
            or ctrl.shape[-1] < 32
            or ctrl.dtype != ttnn.int32
            or ctrl.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError("expected packed INT32 Verify controls")
        physical = [self.md.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in coords]
        first = physical[0]
        # The eighth core sends one control packet per row. A harvested
        # column must never enter the multicast rectangle.
        runtime = []
        for start in range(0, self.cores, 8):
            left = physical[start]
            contiguous = all(c.x == left.x + j and c.y == left.y for j, c in enumerate(physical[start : start + 7]))
            for rank in range(start, start + 8):
                runtime.append([rank, self.T, int(contiguous), left.x, left.y])
        tensors = [ctrl, self.base, *self.cache, *self.outputs]
        # Control, interleaved DRAM and interleaved L1 have separate accessor traits.
        compile_args = (
            [self.T, self.cores, self.limit, ctrl.shape[-1] * 4, first.x, first.y]
            + _acc(ctrl)
            + _acc(self.base)
            + _acc(self.outputs[0])
        )
        common = [x.buffer_address() for x in tensors] + self.frequency_bits
        if row_map is not None:
            common.append(row_map.buffer_address())
            tensors.append(row_map)
        return tensors, compile_args, common, runtime
