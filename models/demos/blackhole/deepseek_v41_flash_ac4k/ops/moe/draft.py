# SPDX-License-Identifier: Apache-2.0
"""Run the model's streamed H8 experts on fixed, position-major DSpark rows."""

from copy import copy
from dataclasses import dataclass

import torch

import ttnn

from . import draft_front
from .draft_h8 import draft_view
from .moe_verify import MoEVerifyLayer, compose


@dataclass(frozen=True)
class _Capacity:
    rows: int

    @property
    def waves(self):
        return (self.rows + 11) // 12


class DraftRows:
    """Static contiguous windows over the same 32-row tile as the Verify operators.

    DSpark always produces five rows per slot, independent of the number of
    proposals consumed by Verify. Never substitute Verify's dynamic 6U map.
    """

    def __init__(self, mesh, rows, *, capacity=None):
        self.mesh = mesh
        self.live_rows = rows
        self.activity = None
        self.wide = None
        self.capacity = _Capacity(capacity or rows)
        self.output = ttnn.zeros(
            [1, 1, self.capacity.rows, 5120],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # One 128-byte moe_verify::Window per 12-row wave. A run must end
        # before the 16-row face boundary or the next face of a partial tile.
        words = torch.zeros(self.capacity.waves, 32, dtype=torch.int32)
        for wave, w in enumerate(words):
            first = wave * 12
            count = min(12, rows - first)
            w[0], w[1] = 1, count
            w[2 : 2 + count] = torch.arange(first, first + count)
            offset = 0
            while offset < count:
                row = first + offset
                n = min(count - offset, 16 - row % 16)
                p = 15 + 3 * int(w[14])
                w[p], w[p + 1], w[p + 2] = offset * 32, row // 16 * 1024 + row % 16 * 32, 32 * n
                w[14] += 1
                offset += n

        grid = mesh.compute_with_storage_grid_size()
        workers = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        placement = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(workers, [1, words.numel()], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.windows = ttnn.from_torch(
            words.reshape(1, -1).repeat(grid.x * grid.y, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=placement,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def padded(self, rows):
        """Expose the existing tile at the dense 6U extent. Keep 5U as its only live interval."""
        if self.live_rows * 6 != rows * 5 or rows not in (6, 12, 24):
            raise ValueError("a dense Draft view reserves six rows per slot")
        view = copy(self)
        view.capacity = _Capacity(rows)
        view.output = ttnn.reshape(self.output, [1, 1, rows, 5120], [1, 1, 32, 5120])
        if view.output.buffer_address() != self.output.buffer_address():
            raise RuntimeError("Draft outputs must share one physical tile")
        return view


class DraftExperts:
    """Keep the exact Draft gate. Use the shared EP4 scratch and the H8 return/ETP8 pipeline."""

    fold = None

    def __init__(self, mesh, config, gate, state, rows, common):
        gu, down, layout = state.splitk_weights(0)
        if layout != "down4":
            raise ValueError("Draft H8 requires Down4 expert weights")
        self.config = config
        self.expert_state = state
        # Bind the shared scratch and layer weights only. The Draft graph owns
        # its row map, dispatch, expert schedule and three-way return protocol.
        self.layer = MoEVerifyLayer(mesh, gate._w, gate._bias, gu, down, paired=rows == 20)
        self.layer.routed.h8 = draft_view(self.layer.routed.h8, 80 if rows == 20 else 48)
        self._bind(rows, common)

    def _bind(self, rows, common):
        if common is None:
            common = DraftRows(self.layer.mesh, rows)
            if rows == 20:
                common.wide = WideExperts(self.layer)
        self.native = self.buffers = common

    def view(self, rows, common):
        other = copy(self)
        other._bind(rows, common)
        return other

    @staticmethod
    def tail_ok():
        return True

    def forward(self, tt_x, tt_scores, tt_indices, layer_id=0):
        if layer_id != 0:
            raise ValueError("each MTP stage owns one expert layer")
        rows = tt_x.shape[0]
        if tuple(tt_indices.shape) != (rows, 1, 1, 3) or tuple(tt_scores.shape) != (rows, 1, 1, 3):
            raise ValueError("Draft H8 expects three selected experts per row")
        return self.dispatch_and_reduce(tt_x, (tt_indices, tt_scores), self.fold)

    def dispatch_and_reduce(self, tt_x, routes, partial):
        # draft_full uses dense operators, while a direct draft() or an
        # inherited width view still passes the original 5U physical shape.
        control = self.native if tt_x.shape[0] == self.native.capacity.rows else self.buffers
        rows = control.capacity.rows
        if tuple(tt_x.shape) != (rows, 1, 1, 5120) or partial is None:
            raise ValueError("Draft H8 requires aligned row-major activations and a shared TP8 partial")
        x = ttnn.to_memory_config(tt_x, ttnn.DRAM_MEMORY_CONFIG)
        from ..draft_router import Dispatch

        if isinstance(routes, Dispatch):
            # No command may copy the partial before the combined dispatch has produced it.
            if partial is not routes.partial or control is not self.buffers:
                raise ValueError("Draft dispatch must bind its prepared shared partial")
            shared = partial
        else:
            shared = ttnn.to_memory_config(partial, ttnn.DRAM_MEMORY_CONFIG)
            if control.activity is not None:
                routes += (control.activity,)
        if control.wide is not None:
            return control.wide.run(self.layer, x, shared, routes, control.output)
        return self._run_windows(x, shared, routes, control)

    def _run_windows(self, x, shared, routes, control):
        from .moe_verify_rows import bind_window

        ws, routed = self.layer.ws, self.layer.routed
        out = control.output
        if control.mesh != routed.mesh or not control.windows.is_allocated():
            raise ValueError("expected a persistent Draft control on the same mesh")
        if out.buffer_address() in (x.buffer_address(), shared.buffer_address()):
            raise ValueError("Draft output cannot alias an input")
        view = out if control.capacity.rows == 12 else ttnn.reshape(out, [1, 1, 12, 5120], [1, 1, 32, 5120])
        if view.buffer_address() != out.buffer_address():
            raise RuntimeError("Draft ETP must bind the original output")
        collective = ws.single_slot_etp if control.capacity.rows == 6 else ws.etp.collective
        for index in range(control.capacity.waves):
            window = control, index
            upstream = draft_front.joined(ws.front, routed, x, shared, ws.partial, window=window, draft_routes=routes)
            joined = compose(routed.mesh, upstream, ws.partial, view, collective, ws.producers)
            ttnn.generic_op(*bind_window(*joined, window))
        return out


class WideExperts:
    """One 20-row exchange fits in the shared B16 paired-owner workspace.

    Allocate only sparse X and metadata. Reads of the shared owner
    pages and 72 source pages are addressed by (slot, row) at stride 80/20.
    """

    def __init__(self, layer):
        from types import SimpleNamespace

        from .moe_h8 import _shard

        ws = layer.ws
        mesh = layer.mesh

        def field(shape, dtype, site=None):
            config = ttnn.L1_MEMORY_CONFIG
            if site is not None:
                config = _shard([site], list(shape[-2:]), ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
            return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, config)

        drain = ws.front.drain
        site = (drain.x, drain.y)
        activations = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 80, 5120]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        fields = (activations, field([1, 80, 3], ttnn.uint16, site), field([1, 80, 3], ttnn.bfloat16, site))
        self.routed = copy(layer.routed)
        self.routed.buffers = SimpleNamespace(tt_dispatch_output_tensors=fields)
        self.routed.records = field([20, 16], ttnn.uint16, (0, 8))
        self.routed.indices = field([20, 1, 1, 6], ttnn.uint16)
        self.routed.scores = field([20, 1, 1, 6], ttnn.bfloat16)
        self.front = copy(ws.front)
        self.front.buffers = self.routed.buffers
        self.collective = copy(ws.etp.collective)
        self.collective.full_tile = True
        self.collective.pipeline_tiles = 4

    def run(self, layer, x, shared, routes, out):
        routed = copy(self.routed)
        routed.gate_up, routed.down = layer.gu, layer.down
        ws = layer.ws
        view = ttnn.reshape(out, [1, 1, 12, 5120], [1, 1, 32, 5120])
        if view.buffer_address() != out.buffer_address():
            raise RuntimeError("Draft ETP must bind the original output")
        upstream = draft_front.joined(self.front, routed, x, shared, ws.partial, draft_routes=routes)
        ttnn.generic_op(*compose(layer.mesh, upstream, ws.partial, view, self.collective, ws.producers))
        return out
