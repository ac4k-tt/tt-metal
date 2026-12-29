# SPDX-License-Identifier: Apache-2.0
"""Return every P-only FP32 vocabulary shard without transferring padded tile rows."""

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.device_head import VOCAB, DSV41DeviceHead
from models.demos.blackhole.deepseek_v41_flash.tt.p_tail import PTail

_GROUPS = 4
_LANES = 8
_SHARD = VOCAB // _LANES


def _is_last_row(logits):
    return tuple(logits.shape) == (1, 1, 1, _SHARD) and logits.dtype == ttnn.float32


class PrefillTail(PTail):
    """Use the release finish buffers, queue and event, changing only the persisted layout."""

    def _persist_outs(self, tok_t, logits):
        # Device sampling has already consumed the ordinary tiled logits.
        # A tile has 32 rows but only the first row of each shard is live.
        if _is_last_row(logits) and logits.layout == ttnn.TILE_LAYOUT:
            rows = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
            self._free(logits, keep=(rows,))
            logits = rows
        return super()._persist_outs(tok_t, logits)


class PrefillHead(DSV41DeviceHead):
    def __init__(self, mesh_device, norm_weight, head_weight=None, norm_eps=1e-6, dtype=None):
        super().__init__(mesh_device, norm_weight, head_weight, norm_eps, dtype)
        # The release Prefill RMSNorm constructor takes the original FP32 row.
        self.norm_weight = norm_weight

    def gather_logits(self, logits):
        """Assemble full host rows after PendingFirst's wait, in SP group then TP lane order."""
        if (
            tuple(self.md.shape) != (_GROUPS, _LANES)
            or not _is_last_row(logits)
            or logits.layout != ttnn.ROW_MAJOR_LAYOUT
            or ttnn.is_tensor_storage_on_device(logits)
        ):
            return super().gather_logits(logits)

        # Each DLPack view borrows one shard. Own the result so a later
        # finish or the release of the host mesh cannot change its values.
        shards = logits.host_buffer()
        result = torch.empty((_GROUPS, _LANES, _SHARD), dtype=torch.float32)
        for group in range(_GROUPS):
            for lane in range(_LANES):
                shard = shards.get_shard(ttnn.MeshCoordinate(group, lane))
                if shard is None:
                    raise RuntimeError(f"Missing P-only logits shard at ({group}, {lane})")
                values = torch.from_dlpack(shard).view(torch.float32)
                result[group, lane].copy_(values.view(_SHARD))
        return result.view(_GROUPS, VOCAB)
