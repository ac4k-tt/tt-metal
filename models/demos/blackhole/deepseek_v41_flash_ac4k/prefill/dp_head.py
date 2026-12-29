# SPDX-License-Identifier: Apache-2.0
"""Device-side last-token projection for four independent, one-chunk TP8 prompts."""

from operator import index

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.device_head import DIM, HC, VOCAB
from models.demos.deepseek_v41_flash_d_p.tt.indirect import TABLE_WORDS, Ind

_GROUPS, _LANES, _ROWS = 4, 8, 32
_SHARD = VOCAB // _LANES


def _indices(lengths):
    words = torch.zeros((_GROUPS, TABLE_WORDS), dtype=torch.int32)
    for group, length in enumerate(lengths):
        last = max(length - 1, 0)
        words[group, 0] = last
        words[group, 1] = last % _ROWS
    return words


class DpHead:
    """One resident output pair, separate from SP4 and Decode.

    Supply DpSink.last_idx to share its device indices. In that case DpSink.update
    uploads the table and both updates must receive the same four lengths.
    Warm forward eagerly before capturing it. Read each result before replaying.
    """

    def __init__(self, m, width, last_idx=None):
        if tuple(m.md.shape) != (_GROUPS, _LANES) or width != _LANES * _ROWS:
            raise ValueError("DP4 head requires four TP8 groups with 256 positions each")
        self.m, self.width = m, width
        self._copies = {}
        self.lengths = (0,) * _GROUPS
        self._own_indices = last_idx is None
        self.last_idx = self._table(self.lengths, device=m.md) if self._own_indices else last_idx
        self.token = self._allocate([1, 1], ttnn.uint32)
        self.logits = self._allocate([1, 1, 1, _SHARD], ttnn.float32)

    def _allocate(self, shape, dtype):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), dtype, ttnn.ROW_MAJOR_LAYOUT, self.m.md, ttnn.DRAM_MEMORY_CONFIG
        )

    def _table(self, lengths, **kwargs):
        return ttnn.from_torch(
            _indices(lengths),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.m.md, dims=(0, None), mesh_shape=(_GROUPS, _LANES)),
            **kwargs,
        )

    def update(self, lengths):
        lengths = tuple(map(index, lengths))
        if len(lengths) != _GROUPS or any(n < 0 or n > self.width for n in lengths):
            raise ValueError(f"Expected four DP lengths in [0, {self.width}]")
        if self._own_indices:
            ttnn.copy_host_to_device_tensor(self._table(lengths), self.last_idx)
        self.lengths = lengths

    def _row(self, tensor):
        from models.demos.deepseek_v41_flash_d_p.tt import ccl
        from models.demos.deepseek_v41_flash_d_p.tt.common import TP_AXIS
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import PageCopy

        if tuple(tensor.shape)[:-1] != (1, 1, _ROWS):
            raise ValueError(f"Expected 32 local hidden rows, got {tensor.shape}")
        width = int(tensor.shape[-1])
        # First select row (n-1) % 32 on every lane. TP gathers just one
        # candidate per chip. Word zero selects its owner (n-1) // 32.
        rm = ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        candidate = self._allocate([1, 1, 1, width], rm.dtype)
        key = (width, rm.dtype)
        if key not in self._copies:
            self._copies[key] = PageCopy(self.m.md, rm, candidate, table=self.last_idx)
        copy = self._copies[key]
        copy(rm, candidate, Ind(1), 0, 1)
        if rm is not tensor:
            ttnn.deallocate(rm)
        gathered = ccl.all_gather(candidate, 2, TP_AXIS)
        selected = self._allocate([1, 1, 1, width], tensor.dtype)
        copy(gathered, selected, Ind(0, shift=5), 0, 1)
        ttnn.deallocate(gathered)
        ttnn.deallocate(candidate)
        tile = ttnn.to_layout(selected, ttnn.TILE_LAYOUT)
        if tile is not selected:
            ttnn.deallocate(selected)
        return tile

    def forward(self, h):
        """Replay-safe device body. The caller retains ownership of both DevH tensors."""
        streams = self._row(h.streams)
        if streams.dtype != ttnn.float32:
            compact = streams
            streams = ttnn.typecast(compact, ttnn.float32)
            ttnn.deallocate(compact)
        streams = ttnn.reshape(streams, [1, 1, HC, DIM])
        pre = ttnn.slice(self._row(h.pre), [0, 0, 0, 0], [1, 1, 1, HC])
        logits = self.m.weights.head.forward(streams, pre)
        token = self.m.weights.head.sample_global(logits, self.m.mc, self.m.ccl)
        ttnn.copy(token, self.token)
        ttnn.copy(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), self.logits)
        return self.token, self.logits

    def read(self, users, want_logits):
        """Return only live users. Host rows own their storage across later replays."""
        if len(users) != _GROUPS:
            raise ValueError("Expected one physical user or None per TP8 group")
        active = {}
        for group, (user, length) in enumerate(zip(users, self.lengths, strict=True)):
            if user is None and length == 0:
                continue
            if not length or user is None or index(user) // self.m.U != group:
                raise ValueError(f"Inconsistent user {user} and length {length} for DP group {group}")
            active[group] = index(user)
        if not active:
            return {}
        tokens = ttnn.from_device(self.token, blocking=not want_logits)
        logits = ttnn.from_device(self.logits) if want_logits else None
        token_shards = ttnn.get_device_tensors(tokens)
        shards = logits.host_buffer() if logits is not None else None
        result = {}
        for group, user in active.items():
            token = int(ttnn.to_torch(token_shards[group * _LANES]).reshape(-1)[0])
            row = None
            if shards is not None:
                row = torch.empty((_LANES, _SHARD), dtype=torch.float32)
                for lane in range(_LANES):
                    shard = shards.get_shard(ttnn.MeshCoordinate(group, lane))
                    if shard is None:
                        raise RuntimeError(f"Missing DP logits shard at ({group}, {lane})")
                    row[lane].copy_(torch.from_dlpack(shard).view(torch.float32).view(_SHARD))
                row = row.view(VOCAB)
            result[user] = token, row
        return result
