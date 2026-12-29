# SPDX-License-Identifier: Apache-2.0
"""Static rank-local interface for the eight selecting layers of each TP8 group."""

from dataclasses import dataclass

import ttnn

from ..graph import SELECT as SELECTORS
from . import blocks, exchange, layer


@dataclass(frozen=True)
class Weights:
    wiq: ttnn.Tensor
    gate: ttnn.Tensor


@dataclass(frozen=True)
class Inputs:
    h: ttnn.Tensor
    qr: ttnn.Tensor
    phase: ttnn.Tensor


@dataclass(frozen=True)
class Invocation:
    layer_id: int
    operands: list
    descriptor: ttnn.MeshProgramDescriptor
    ids: ttnn.Tensor

    def __call__(self):
        ttnn.generic_op(self.operands, self.descriptor)
        return self.ids


class Indexer:
    """Bind once at startup. K, occupancy and lengths are runtime control fields.

    The caller retains ownership of the visible caches, row phases and weights.
    Issue the bound invocations in layer order within the model trace. Results
    survive until the next selecting layer.
    """

    def __init__(self, md, batch, ctrl, keys):
        width = max(k.shape[-2] for k in keys.values())
        users = batch // 4
        if tuple(ctrl.shape) != (users, 8) or ctrl.dtype != ttnn.int32 or ctrl.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("expected row-major control words [active,n_valid,position,rank,...]")
        for k in keys.values():
            if tuple(k.shape) != (users, 1, k.shape[-2], 128) or k.shape[-2] < 512 or k.shape[-2] % 32:
                raise ValueError("a key slab must have shape [U,1,W,128], W>=512, W%32==0")
        self.ws = ws = layer.Workspace(md, batch, width)
        self.exchange = exchange.Exchange(ws)
        self.pool = blocks.BlockPool(ws, self.exchange)
        self.ctrl, self.keys = ctrl, dict(keys)
        self.ids = exchange.output(ws)
        self.bound = {}

    def bind(self, layer_id, x, w):
        if layer_id in self.bound or layer_id not in SELECTORS:
            raise ValueError("bind a selecting layer only once")
        if layer_id > 20 and 20 not in self.bound:
            raise ValueError("L20 must publish its mask before reselection")
        t = self.ws.t
        for v, shape, dtype in (
            (x.h, (1, 1, t, 5120), ttnn.bfloat16),
            (x.qr, (1, 1, t, 1280), ttnn.bfloat16),
            (w.wiq, (1, 1, 1280, 4096), ttnn.bfloat8_b),
            (w.gate, (1, 1, 5120, 32), ttnn.bfloat16),
        ):
            if tuple(v.shape) != shape or v.dtype != dtype or v.layout != ttnn.TILE_LAYOUT:
                raise ValueError(f"expected tiled {shape} {dtype}, got {v.shape} {v.dtype} {v.layout}")
        expected = ((t, 64), ttnn.ROW_MAJOR_LAYOUT)
        if (tuple(x.phase.shape), x.phase.layout) != expected or x.phase.dtype != ttnn.bfloat16:
            raise ValueError("expected VerifyL0 BF16 row-major [T,64] pairs")
        ids = self.ids
        args, desc = self.ws.local(
            x.h,
            x.qr,
            self.ctrl,
            self.ctrl,
            x.phase,
            w.wiq,
            w.gate,
            self.keys[min(layer_id, 20)],
            2 if layer_id < 20 else 1,
            self.exchange,
            ids,
            build_pool=self.pool if layer_id == 20 else None,
            use_pool=self.pool if layer_id > 20 else None,
        )
        call = Invocation(layer_id, args, desc, ids)
        self.bound[layer_id] = call
        return call
