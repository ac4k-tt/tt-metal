# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import spec_attention as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM, NH

from .attention import DSV41Attention, DSV41CompressedAttention


class _PagedMixin(_tt._PagedMixin):
    def _finish(self, o, st):
        """``DSV41Attention._finish`` for any T: ``nlp_concat_heads_decode`` needs a RECTANGULAR core grid for its sharded input (T = 8, 16, 24 or < 8 work;
        T = 10, 12, 20, ... fail with 'bad optional access'): pad the token rows to a multiple of 8 first (the padded rows are ignored).
        """
        T = self.T
        if (
            T <= 8 or T % 8 == 0 or T > 32 or o.layout == ttnn.ROW_MAJOR_LAYOUT
        ):  # (row-major: DSV41_ATTN_POSTFUSE, any T <= 32)
            return super()._finish(o, st)
        Tp = -(-T // 8) * 8
        # DSV41_ATTN_POSTFUSE (stock-exact glue) has priority: with it on, the T=10/12/20.. rotation is the stock unfused formula wherever the glue ran (row-major o, returned
        # above), and FINISH_FUSED_ROPE (last-bit different) is gated off for any other path too, so the formula is the same at every T
        if (
            os.environ.get("DSV41_SPEC_FINISH_FUSED_ROPE", "0") == "1"
            and os.environ.get("DSV41_ATTN_POSTFUSE", "0") != "1"
        ):
            # the inverse RoPE as the in-place partial-RoPE program of the T <= 8 / T % 8 == 0 path (mul + 512x512 matmul + addcmul is ~47 us per layer at T = 10 / 12 / 20)
            o = self._rope_heads(o, st["Ch"], st["nSh"], memory_config=ttnn.DRAM_MEMORY_CONFIG, fused_users=T)
        else:
            o = self._rope_heads(o, st["Ch"], st["nSh"], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = ttnn.pad(o, [(0, 0), (0, Tp - T), (0, 0), (0, 0)], 0.0)
        cfg = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(Tp, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        c = ttnn.experimental.nlp_concat_heads_decode(ttnn.to_memory_config(o, cfg), num_heads=NH)
        c = ttnn.to_memory_config(c, ttnn.DRAM_MEMORY_CONFIG)
        part = self._lin(self._lin(c, self.wo_a, "OA"), self.wo_b, "OB")
        out = self._reduce_output_projection(part)
        return ttnn.reshape(out, (1, 1, T, 5120), (1, 1, 32, 5120))


class SpecWindowAttention(_tt.SpecWindowAttention, _PagedMixin, DSV41Attention):
    pass


class SpecCompressedAttention(_tt.SpecCompressedAttention, _PagedMixin, DSV41CompressedAttention):
    pass
