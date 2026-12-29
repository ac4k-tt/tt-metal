# SPDX-License-Identifier: Apache-2.0
"""First proposal after the Prefill taps have initialized the selected MTP rings."""

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mtp import BLOCK


def seed_inputs(graph, selected, lengths, first, mapper):
    """Publish one seed per physical slot into the same buffers that acceptance updates."""

    def upload(target, values):
        host = ttnn.from_torch(
            values.reshape(-1, 1).to(torch.int32).contiguous(),
            dtype=target.dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper,
        )
        ttnn.copy_host_to_device_tensor(host, target)

    # Seeding replays Draft without a preceding Verify. Set the active
    # flags for this replay only. The next L0 overwrites the whole page.
    if getattr(graph, "slot_page", None) is not None:
        page = torch.zeros((4, 32), dtype=torch.int32)
        page[:, : graph.drafter.U] = selected.reshape(4, graph.drafter.U)
        host = ttnn.from_torch(page, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, graph.slot_page)
    # Prefill starts a new proposal without running a Verify history
    # producer. Publish only this batch's physical slots on the same CQ.
    blocks = getattr(getattr(graph, "drafter", None), "blocks", None)
    if blocks is not None and blocks.activity is not None:
        mask = torch.zeros((4, 32), dtype=torch.int32)
        bits = 1 << torch.arange(blocks.users, dtype=torch.int32)
        mask[:, 0] = (selected.reshape(4, blocks.users).to(torch.int32) * bits).sum(1)
        host = ttnn.from_torch(mask, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, blocks.activity)
    upload(graph.token, torch.where(selected, first, 0))
    upload(graph.frontier, torch.where(selected, lengths - 1, 0))


def read_seed(mesh, packet, slots):
    """Read one TP leader per group, undo the block-major output order and unpack confidence."""
    rows, cols = tuple(mesh.shape)
    devices = ttnn.get_device_tensors(packet)
    copies = [ttnn.from_device(devices[r * cols], blocking=False) for r in range(rows)]
    ttnn.synchronize_device(mesh)
    words = torch.stack([copy.to_torch().reshape(2, BLOCK, slots) for copy in copies]).long()
    ids, confidence = words.permute(1, 0, 3, 2).reshape(2, rows * slots, BLOCK)
    return ids, confidence.float() / 65535.0
