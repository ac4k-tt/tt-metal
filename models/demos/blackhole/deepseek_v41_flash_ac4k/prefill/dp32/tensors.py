# SPDX-License-Identifier: Apache-2.0
"""Model tensors on a batch of complete, local attention replicas."""

import torch

import ttnn

from ...upstream.flash_d_p.tt.common import DRAM


def replica(mesh, x, dtype, tiled=True):
    return ttnn.from_torch(
        x.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def distinct(mesh, x, dtype, tiled=False, *, target=None):
    """Input [rank,rows,columns], local [1,1,rows,columns]."""
    r, c = tuple(mesh.shape)
    if x.ndim != 3 or x.shape[0] != r * c:
        raise ValueError("One local matrix per data-parallel rank is required")
    host = ttnn.from_torch(
        x.reshape(r, c, *x.shape[1:]).contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(r, c), dims=(0, 1)),
    )
    if target is None:
        return ttnn.to_device(host, mesh, memory_config=DRAM)
    ttnn.copy_host_to_device_tensor(host, target)
    return target


def rows_of(t, start, length):
    n = int(t.shape[2])
    if start == 0 and n == length:
        return t
    return ttnn.slice(t, [0, 0, start, 0], [1, 1, start + length, t.shape[-1]], memory_config=DRAM)


class Angles:
    """One local sequence, repeated independently at every DP rank."""

    stock = True
    pairs = None
    half = 32

    def __init__(self, mesh, cfg, layer, capacity, stride=1):
        from ...upstream.flash_d_p.reference.ds41_ref import rope_table
        from ...upstream.flash_d_p.tt.kv import rope_freqs
        from ...upstream.flash_d_p.tt.rope import pair_table, rot_mats

        self.stride = stride
        table = rope_table(rope_freqs(cfg, layer), torch.arange(0, capacity, stride))
        self.tables = tuple(replica(mesh, t.reshape(1, 1, -1, 64), ttnn.bfloat16) for t in pair_table(table))
        self.trans, self.trans_inv = rot_mats(mesh)
        self.current = None

    def bind(self, start, rows):
        if start % self.stride or rows % self.stride:
            raise ValueError("Partial rotary group")
        self.start = start
        self.current = tuple(rows_of(t, start // self.stride, rows // self.stride) for t in self.tables)

    def rows(self, start, length, tp_split=False):
        if start != self.start:
            raise ValueError("Rotary input is not bound to this prompt block")
        return self.current

    def free(self, *unused):
        # The batch owns the shared slices until all layers have consumed them.
        pass
