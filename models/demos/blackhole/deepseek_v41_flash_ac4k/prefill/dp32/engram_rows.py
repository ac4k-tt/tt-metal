# SPDX-License-Identifier: Apache-2.0
"""Form rank-local Engram projection tiles directly from the model's original e4m3/e8m0 table."""

from functools import lru_cache

import torch

import ttnn

from ...upstream.flash_d_p.reference.ngram import DEAD
from ...upstream.flash_d_p.tt import engram_host_cpp as native
from ...upstream.flash_d_p.tt.engram_bfp8 import _EXP, _GAPS, _ZERO


@lru_cache(maxsize=1)
def device_pack_table():
    # Real e4m3fn values use at most four significant bits, so the first
    # pack rounding cannot change them. At the shared exponent, the chip
    # rounds exact halves away from zero. Host BFP8 conversion uses RNE.
    code = torch.arange(256, dtype=torch.uint8)
    raw = code.view(torch.float8_e4m3fn).float().nan_to_num()
    frac, _ = torch.frexp(raw.abs())
    scale = torch.exp2(7 - torch.arange(_GAPS, dtype=torch.float32))
    mag = (frac[:, None] * scale + 0.5).floor_().to(torch.uint8).clamp_max_(127)
    sign = code[:, None] & 128
    return _EXP.int(), _ZERO, torch.where(mag == 0, 0, mag | sign).contiguous()


class EngramRows:
    def __init__(self, mesh, hasher, table, i, threads):
        self.mesh = mesh
        self.hasher = hasher
        self.table = table
        if table.dim != 256 or hasher.tail_len * hasher.n_heads != 24:
            raise ValueError("Engram requires twenty-four 256-element rows per token")
        self.threads = threads
        self.job = native.build().engram_job_raw
        self.compact = [torch.from_numpy(a) for a in native._hash_consts(hasher, i)]
        self.codec = device_pack_table()
        self.bank = None
        self.last = None

    def fill(self, ids, tail, output):
        h, t = self.hasher, self.table
        if ids.dtype not in (torch.int64, torch.int32) or not ids.is_contiguous():
            raise ValueError("Expected a contiguous integer token vector")
        step = ids.numel()
        if output.numel() != step * 6144 * 17 // 16 or output.dtype != torch.uint8 or not output.is_contiguous():
            raise ValueError("Unexpected BFP8_B staging buffer")
        if tail.dtype != torch.int64 or not tail.is_contiguous() or tail.numel() != h.tail_len:
            raise ValueError("Expected contiguous compressed history for one request")
        new = torch.empty_like(tail)
        valid, badi, badr, okay, _, _ = self.job(
            ids.data_ptr(),
            ids.dtype == torch.int32,
            step,
            step,
            tail.data_ptr(),
            0,
            new.data_ptr(),
            *(a.data_ptr() for a in self.compact),
            h.tail_len,
            self.compact[0].numel(),
            h.max_ngram_size,
            h.n_heads,
            int(h.pad_id),
            int(DEAD),
            t.weight.data_ptr(),
            t.weight.stride(0),
            t.scale.data_ptr(),
            t.scale.stride(0),
            t.num_rows,
            t.dim,
            t.scale.shape[1],
            *(a.data_ptr() for a in self.codec),
            _GAPS,
            [output.data_ptr()],
            step,
            self.threads,
            True,
        )
        if valid != step or badi or badr or not okay:
            raise ValueError("Invalid Engram row or history")

    def gather(self, tokens, prefix, target=None):
        size = tuple(tokens.shape)
        n, rows = size
        if n != self.mesh.get_num_devices() or rows % 32:
            raise ValueError("Expected complete Engram tiles for each device")
        if self.last != size:
            tensor = ttnn.allocate_tensor_on_host(
                ttnn.Shape([1, 1, rows, 6144]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, self.mesh
            )
            host = tensor.host_buffer()
            bufs = [
                torch.from_dlpack(host.get_shard(ttnn.MeshCoordinate(*divmod(p, self.mesh.shape[1])))) for p in range(n)
            ]
            self.bank = ttnn.from_host_shards(ttnn.get_device_tensors(tensor), self.mesh.shape), bufs, tensor
            self.last = size
        tensor, bufs, _ = self.bank
        tails = self.hasher.token_map[prefix.long()] if prefix is not None else self.hasher.new_tail().expand(n, -1)
        for ids, hist, out in zip(tokens, tails, bufs, strict=True):
            self.fill(ids, hist, out)
        if target is None:
            return ttnn.to_device(tensor, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy_host_to_device_tensor(tensor, target)
        return target
