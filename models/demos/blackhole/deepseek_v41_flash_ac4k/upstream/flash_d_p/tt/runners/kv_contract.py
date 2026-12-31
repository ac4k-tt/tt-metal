# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Slab geometry and per-slot bindings for paged Prefill on a single Galaxy."""

from __future__ import annotations

import ttnn

from ..attention import SNAP, WindowGeometry, window_keep
from ..compressor import (
    FP8_ROW_BYTES,
    index_k_fp8,
    reindex_alias,
    reindex_layers,
)
from ..served import CacheSlab, alloc_served

RECORD = 32  # tokens per record (tools/launch_harness/tables.py: chunk_n_tokens)
CONFIG_ORDER = ("0_window_kv", "1_compress_kv_r2", "2_index_k_r2", "3_compress_kv_r1", "4_index_k_r1")


def served_configs(cfg, layer_ids: list[int], keep: str | None = None) -> list[dict]:
    """The table configs of these served model layers (engine index k = position in ``layer_ids``), table order.
    ``keep`` (WINDOW_KV_KEEP; None: the setting): full = 0_window_kv of every position; snapshot128 (P.42) = the
    128-row snapshot (``snapshot``: tensor_type Snapshot, ``seq`` 128); ring | none (P.32) = no 0_window_kv (the slot's
    window rows are its state's ring). Each config's ``alloc``: the layers its tensor holds slabs for (REINDEX_SERVE=
    alias: the KV sources only; ``of`` maps an alias layer to its source)."""
    keep = keep or window_keep()
    out = []
    if keep == "full":
        out.append(
            dict(
                name=CONFIG_ORDER[0], kind="window_kv", ratio=1, width=cfg.head_dim, dedup=True, layers=list(layer_ids)
            )
        )
    elif keep == "snapshot128":
        out.append(
            dict(
                name=CONFIG_ORDER[0],
                kind="window_kv",
                ratio=1,
                width=cfg.head_dim,
                dedup=False,
                layers=list(layer_ids),
                snapshot=True,
                seq=SNAP,
            )
        )
    fp8 = index_k_fp8()
    for r, (cn, ik) in ((2, CONFIG_ORDER[1:3]), (1, CONFIG_ORDER[3:5])):
        src = [i for i in layer_ids if cfg.is_kv_source(i) and cfg.ratio(i) == r]
        if src:
            out.append(dict(name=cn, kind="compress_kv", ratio=r, width=cfg.head_dim, dedup=True, layers=src))
            idx = dict(name=ik, kind="index_k", ratio=r, width=cfg.index_dim, dedup=False, layers=src)
            if fp8:  # P.39: Blaze's rows, also under the re-index layers reading these keys (source of each: "of")
                mirrors = {j: i for i in src for j in reindex_layers(cfg, layer_ids, i)}
                idx.update(fp8=True, layers=sorted(src + list(mirrors)), of=mirrors)
                if mirrors and reindex_alias():  # P.42: their entries are the source's records; slabs for src only
                    idx.update(alias=True, alloc=list(src))
            out.append(idx)
    for c in out:
        c.setdefault("alloc", list(c["layers"]))
        c.setdefault("seq", None)  # (None: max_seq, a KV config)
        c["rows"] = RECORD // c["ratio"]  # rows per record
        c["row_bytes"] = FP8_ROW_BYTES if c.get("fp8") else c["width"] * 2
        c["alloc_width"] = FP8_ROW_BYTES if c.get("fp8") else c["width"]  # elements a row of the tensor
        c["dtype"] = ttnn.uint8 if c.get("fp8") else ttnn.bfloat16
        c["record_bytes"] = c["rows"] * c["row_bytes"]
        c["engine"] = [layer_ids.index(i) for i in c["layers"]]
    return out


class DS41ContractKV:
    """The engine-owned served caches + their address table (see the module docstring)."""

    def __init__(self, mesh, cfg, layer_ids: list[int], max_seq: int, chunk: int, num_users: int):

        self.mesh, self.cfg, self.layer_ids = mesh, cfg, list(layer_ids)
        self.max_seq, self.chunk, self.num_users = int(max_seq), int(chunk), int(num_users)
        self.geo = g = WindowGeometry(mesh, chunk)
        assert self.max_seq % self.chunk == 0, (max_seq, chunk)
        from ..attention import window_keep

        self.window_keep = window_keep()  # (P.32: ring | none hold no 0_window_kv here; P.42: snapshot128 its snapshot)
        self.configs = served_configs(cfg, self.layer_ids, self.window_keep)
        self.by_config = {}
        for c in self.configs:
            stripe = g.stripe if (c["dedup"] and g.tp > 1) else g.w
            c["stripe"] = stripe
            # local token rows per chip (P.42 snapshot: its 128 rows, every chip)
            c["tok_rows"] = SNAP if c.get("snapshot") else (self.max_seq // self.chunk) * stripe
            assert c["tok_rows"] % RECORD == 0 and stripe % RECORD == 0, (c["name"], stripe)
            self.by_config[c["name"]] = alloc_served(
                mesh,
                c["alloc_width"],
                c["tok_rows"] // c["ratio"],
                c["rows"],
                self.num_users * len(c["alloc"]),
                c["dedup"],
                dtype=c["dtype"],
            )

    def slabs(self, slot: int) -> dict:
        """{model layer: {config name: CacheSlab}} of one slot (what DS41DeviceState binds)."""
        assert 0 <= slot < self.num_users, (slot, self.num_users)
        out = {}
        for c in self.configs:
            t, n = self.by_config[c["name"]], len(c["alloc"])
            for row, layer in enumerate(c["alloc"]):
                out.setdefault(layer, {})[c["name"]] = CacheSlab(t, slot, row, n)
        return out
