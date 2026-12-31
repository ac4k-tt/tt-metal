# SPDX-License-Identifier: Apache-2.0
"""One disjoint column layout of the model's Engram rows on a DP32 mesh."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import ttnn

from ...ops.moe.ep32 import routing
from ...ops.moe.ep32.program import DRAM, buffer
from ...ops.prefill_gather.pages import transfer
from ...upstream.flash.tt.ckpt_stamp import ensure_stamp
from ...upstream.flash_d_p.reference.ds41_ref import Config
from ...upstream.flash_d_p.reference.weights import Checkpoint, EngramTable
from ...upstream.flash_d_p.tt import engram_host_cpp as native
from ...upstream.flash_d_p.tt.engram import engram_hasher
from ...upstream.flash_d_p.tt.engram_bfp8 import _GAPS
from ...upstream.flash_d_p.tt.page_copy import page_copy
from .engram_rows import device_pack_table
from .tensors import distinct

HEADS, DIM, RANKS = 24, 256, 32
COLS = HEADS * DIM // RANKS
ROW_BYTES = COLS + COLS // 16


def _length(hasher, layer):
    buckets = hasher.primes[hasher.layer_ids.index(layer)].flatten()
    if buckets.numel() != HEADS:
        raise ValueError("Expected 24 Engram lookups per token")
    # The exponent plane has 16 rows per page. Align both planes for
    # chunked upload to the 8 interleaved banks.
    length = (int(buckets.max()) + 2047) // 2048 * 2048
    if length * ROW_BYTES >= 2**32:
        raise ValueError("Engram shard exceeds the device tensor size limit")
    return length


def _pack_layer(source, hasher, layer, dest, threads):
    length = _length(hasher, layer)
    li = hasher.layer_ids.index(layer)
    offsets = hasher.offsets[li].tolist()
    sizes = hasher.primes[li].flatten().tolist()
    if source.dim != DIM or source.num_rows != sum(sizes) or source.scale.shape[1] != DIM // 32:
        raise ValueError("Unexpected Engram table geometry")
    pack = native.build().pack
    exp, zero, byte = device_pack_table()
    with TemporaryDirectory(dir=dest.parent) as scratch:
        for rank in range(RANKS):
            path = Path(scratch) / f"{rank:02}.raw"
            storage = torch.from_file(str(path), shared=True, size=length * ROW_BYTES, dtype=torch.uint8)
            values = storage[: length * COLS].view(length, COLS)
            exponents = storage[length * COLS :].view(length, COLS // 16)
            left = rank * COLS
            right = left + COLS
            # A 192-column stripe may intersect two 256-column lookups.
            # Their row indices are independent. Store them side by side.
            for head in range(left // DIM, (right - 1) // DIM + 1):
                first = max(left, head * DIM)
                width = min(right, (head + 1) * DIM) - first
                src, dst = first - head * DIM, first - left
                start, count = offsets[head], sizes[head]
                w = source.weight[start : start + count, src : src + width]
                scale = source.scale[start : start + count, src // 32 : (src + width) // 32]
                pack(
                    w.data_ptr(),
                    w.stride(0),
                    scale.data_ptr(),
                    scale.stride(0),
                    count,
                    width,
                    width // 32,
                    exponents[:, dst // 16 :].data_ptr(),
                    COLS // 16,
                    values[:, dst:].data_ptr(),
                    COLS,
                    exp.data_ptr(),
                    zero.data_ptr(),
                    byte.data_ptr(),
                    _GAPS,
                    threads,
                )
        Path(scratch).rename(dest)


def prepare_engrams(checkpoint, cache, *, threads=8):
    """Prepare the optional resident lookup table with the same rounding as the host projection input."""
    root = Path(cache)
    if not (root / "ckpt_id.json").is_file() and any(root.glob("*/*.raw")):
        raise ValueError("Existing Engram columns have no checkpoint identity")
    ensure_stamp(root, str(checkpoint))
    hasher = engram_hasher(str(checkpoint), Config.from_dir(str(checkpoint)))
    ck = Checkpoint(str(checkpoint))
    for layer in hasher.layer_ids:
        target = root / str(layer)
        if not target.exists():
            _pack_layer(EngramTable(ck, layer), hasher, layer, target, threads)
        _paths(target, _length(hasher, layer))


def _paths(root, length):
    paths = [root / f"{i:02}.raw" for i in range(RANKS)]
    for path in paths:
        if path.stat().st_size != length * ROW_BYTES:
            raise ValueError(f"Unexpected Engram shard size in {path}")
    return paths


def _load(mesh, base, length):
    paths = _paths(base, length)
    total = length * ROW_BYTES // COLS
    out = buffer(mesh, (1, 1, total, COLS), ttnn.uint8)
    parts = 16
    block = total // parts
    host = ttnn.allocate_tensor_on_host(ttnn.Shape([1, 1, block, COLS]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh)
    shard_map = host.host_buffer()
    views = [
        torch.from_dlpack(shard_map.get_shard(ttnn.MeshCoordinate(*divmod(j, 4)))).view(torch.uint8).reshape(-1)
        for j in range(RANKS)
    ]
    staging = ttnn.from_host_shards(ttnn.get_device_tensors(host), mesh.shape)
    with ExitStack() as stack:
        files = [stack.enter_context(p.open("rb", buffering=0)) for p in paths]
        for offset in range(parts):
            for stream, dest in zip(files, views, strict=True):
                if stream.readinto(dest.numpy()) != block * COLS:
                    raise OSError(f"Incomplete Engram table read from {stream.name}")
            shard = ttnn.to_device(staging, mesh, memory_config=DRAM)
            page_copy(shard, out, 0, offset * block, block)
            ttnn.synchronize_device(mesh)
            del shard
    return out


class EngramColumns:
    def __init__(self, mesh, ranks, hasher, layer, cache):
        self.mesh, self.ranks = mesh, ranks
        self.hasher, self.layer = hasher, layer
        self.length = _length(hasher, layer)
        self.offsets = hasher.offsets[hasher.layer_ids.index(layer)]
        self.table = _load(mesh, Path(cache) / str(layer), self.length)

    def gather(self, tokens, prefix, target=None):
        """Upload row numbers, relative to the bucket containing each head."""
        tail = self.hasher.new_tail().expand(RANKS, -1) if prefix is None else self.hasher.token_map[prefix.long()]
        values = torch.empty(RANKS, tokens.shape[1], HEADS, dtype=torch.int64)
        for j in range(RANKS):
            values[j], _ = native.ngram_hashes(self.hasher, tokens[j], self.layer, tail[j], threads=4)
        values -= self.offsets
        ids = torch.zeros(RANKS, tokens.shape[1], 32, dtype=torch.int32)
        ids[:, :, :HEADS] = values
        return distinct(self.mesh, ids, ttnn.uint32, target=target)

    def fetch(self, ids):
        # Keep the two request coordinates distinct through the return.
        # After each all-to-all the matching coordinate is local, with
        # all feature columns of that axis concatenated in physical order.
        width = ids.shape[2]
        ids = routing.gather(ids)
        rows, cols = tuple(self.mesh.shape)
        result = buffer(self.mesh, (rows, cols, width, COLS), ttnn.bfloat8_b, True)
        transfer("engram_columns", [ids, self.table, self.ranks, result], (rows * cols * width, self.length), 551)
        for axis in (1, 0):
            result = ttnn.experimental.all_to_all_async_generic(
                result, in_dim=3, out_dim=axis, cluster_axis=axis, num_links=2, memory_config=DRAM
            )
        return result
