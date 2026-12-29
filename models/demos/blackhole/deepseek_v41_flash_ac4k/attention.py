# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import attention as _tt
from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
from models.demos.blackhole.deepseek_v41_flash.tt.attention import DIM, NH, _ucfg32

from .galaxy_topology import try_recursive_halving


class DSV41Attention(_tt.DSV41Attention):
    def _reduce_output_projection(self, part):
        scattered = try_recursive_halving(
            getattr(self, "mesh_device", None), "attention", part, self.T, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        if scattered is None:
            return self.mesh_config.allreduce(part, self.ccl, axis=1)
        part.deallocate(True)
        kwargs = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
        gathered = self.mesh_config.allgather(scattered, self.ccl, axis=1, dim=3, **kwargs)
        scattered.deallocate(True)
        return gathered

    def _finish(self, o, st):
        """o [1,T,9,512] attention output -> inverse RoPE, grouped output projection, all-reduce -> [1,1,T,5120]."""
        if self.T > 32:  # spec verify with > 32 rows: nlp_concat_heads_decode takes <= 32 users per call
            o = self._rope_heads(o, st["Ch"], st["nSh"], fused_users=self.T)
            cs = []
            for r in range(0, self.T, 32):
                oc = ttnn.to_memory_config(ttnn.slice(o, [0, r, 0, 0], [1, r + 32, o.shape[2], o.shape[3]]), _ucfg32())
                cs.append(
                    ttnn.to_memory_config(
                        ttnn.experimental.nlp_concat_heads_decode(oc, num_heads=NH), ttnn.DRAM_MEMORY_CONFIG
                    )
                )
            c = ttnn.concat(cs, dim=2)
            part = self._lin(self._lin(c, self.wo_a, "OA"), self.wo_b, "OB")
            out = self.mesh_config.allreduce(part, self.ccl, axis=1)
            return ttnn.reshape(out, (1, 1, self.T, DIM))
        if getattr(self, "_s2post_out", None) is o:  # DSV41_S2_POST: sdpa2 already wrote rope_concat's output
            self._s2post_out = None
            c = o
        elif (
            o.layout == ttnn.ROW_MAJOR_LAYOUT
        ):  # DSV41_ATTN_POSTFUSE: the raw SDPA output [1,32,T,512] -> inverse RoPE + head concat in one program
            c = AF.rope_concat(
                o,
                st["Ch"],
                st["nSh"],
                self.T,
                NH,
                compact=self._skin_on() and os.environ.get("DSV41_SKINNY_COMPACT", "1") == "1",
            )
        else:
            o = self._rope_inv(o, st)
            c = ttnn.experimental.nlp_concat_heads_decode(o, num_heads=NH)  # [1,1,32,9*512], L1 width sharded
            c = ttnn.to_memory_config(c, ttnn.DRAM_MEMORY_CONFIG)  # wo_a is 2x faster from interleaved DRAM
        if self._skin_on() and (c.layout == ttnn.ROW_MAJOR_LAYOUT or tuple(c.shape) == (1, 1, 32, 4608)):
            part = self._skin(c, self.T)
        else:
            part = self._lin(self._lin(c, self.wo_a, "OA"), self.wo_b, "OB")
        if getattr(
            self, "_ft_defer", False
        ):  # DSV41_FUSE_TAIL: the layer fuses the all-reduce with the mHC post (tt/fuse_tail_ar.py)
            self._ft_defer = False
            from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

            if _FT.applies(self.mesh_device, self.T, part):
                return _FT.FusedPartial(part)
        out = self._reduce_output_projection(part)
        return ttnn.reshape(
            out, (1, 1, self.T, DIM), (1, 1, 32, DIM)
        )  # nlp_concat_heads_decode pads the rows to 32: view back to T


class DSV41CompressedAttention(_tt.DSV41CompressedAttention, DSV41Attention):
    pass
