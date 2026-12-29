# SPDX-License-Identifier: Apache-2.0
"""Run up to four short prompts on the resident P model's small geometry."""

import copy
from functools import partial
from types import SimpleNamespace

import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import ccl, engram_host_cpp, trace_overlap
from models.demos.deepseek_v41_flash_d_p.tt.common import TP_AXIS
from models.demos.deepseek_v41_flash_d_p.tt.engram import engram_tail
from models.demos.deepseek_v41_flash_d_p.tt.p_trace_set import TraceKey

from .dp_attention import DpAttention
from .dp_head import DpHead
from .dp_store import DpSink, supports_hit
from .schedule import GROUPS, HIT, WIDTH


def _inputs(wave, users_per_group, vocab, start=0):
    histories = [None] * GROUPS
    users, lengths = [None] * GROUPS, [0] * GROUPS
    tokens = torch.zeros(GROUPS, WIDTH, dtype=torch.int32)
    for item in wave:
        u, n = int(item.user), int(item.end) - start
        group = u // users_per_group
        if not 0 <= group < GROUPS or users[group] is not None or item.start != start or not 0 < n <= WIDTH:
            raise ValueError(f"Invalid DP4 request for user {u} at [{item.start}, {item.end})")
        ids = torch.as_tensor(item.tokens).reshape(-1)[: start + n].long()
        if ids.numel() != n + start or int(ids.min()) < 0 or int(ids.max()) >= vocab:
            raise ValueError(f"Invalid text tokens for DP4 user {u}")
        histories[group] = ids
        tokens[group, :n] = ids[start:]
        users[group], lengths[group] = u, n
    return users, lengths, tokens, histories


class _GroupEngram:
    """P's packed rows, with an independent n-gram history per TP8 group."""

    def __init__(self, model, layer):
        self.rows = model.engram[layer]
        self.share = model._engram_share[layer]
        self.full = model._engram_full[layer]
        self.tp = model.tp
        self.stripe = WIDTH // self.tp
        self.tail = self.rows.new_tail().long().contiguous()
        # Reuse the P weights and pinned device input. A private host staging
        # buffer keeps a pending SP prepack entirely independent of DP input.
        staging = copy.copy(self.rows)
        staging._staged_tp = None
        self.host, _, outs = staging._staging_tp(self.stripe)
        self.groups = [outs[i : i + self.tp] for i in range(0, len(outs), self.tp)]

    def close(self):
        # The release's packer caches pointers to the staging views. Drop
        # only this instance's entries after the last upload has drained.
        for outputs in self.groups:
            engram_host_cpp._OUTS.pop(("raw", id(outputs)), None)
        self.groups.clear()

    def fill(self, tokens, lengths, histories, start):
        w, sc = self.rows.table_bytes()
        for r, outputs in enumerate(self.groups):
            history = histories[r]
            tail = self.tail if not start or history is None else engram_tail(history, start, self.rows)
            engram_host_cpp.fill_job_raw(
                self.rows.hasher,
                self.rows.layer,
                tokens[r],
                tail,
                w,
                sc,
                outputs,
                self.stripe,
                self.rows.threads,
                valid=lengths[r],
            )
        ttnn.copy_host_to_device_tensor(self.host, self.share)

    def gather(self, ctx):
        if ccl.fabric() and ccl._fits(self.share, 2):
            ccl.all_gather(self.share, 2, TP_AXIS, out=self.full)
            return self.full
        return ccl.all_gather(self.share, 2, TP_AXIS)


class DpPrefillGraph:
    """Own position, mask and scatter tables. Borrow all P weights and inputs."""

    key = TraceKey(GROUPS * WIDTH, "ac4k_dp4", False, 0)
    hit_key = TraceKey(GROUPS * WIDTH, "ac4k_dp4_hit", False, 0)

    def __init__(self, m, backend):
        self.backend = backend
        self.md = m.md
        runtime = backend.p.runtime
        self.traces = runtime.ptraces
        self._captured = {}
        if self.traces is None or self.key.chunk not in backend.sizes:
            raise ValueError("Adaptive prefill requires P's traced 1024-token lane")
        with backend.p.as_size(self.key.chunk):
            self.model = backend.p.model
            self.ids = runtime._ptrace_ids
        if self.ids is None or self.model.engram.keys() != self.model._engram_share.keys():
            raise ValueError("Adaptive prefill requires pinned embedding and host Engram inputs")
        self.mapper = ttnn.ShardTensor2dMesh(self.md, mesh_shape=tuple(self.md.shape), dims=(0, None))
        self.engram = {i: _GroupEngram(self.model, i) for i in self.model.engram}
        apc = getattr(m, "apc_paged", None)
        self.hit = bool(
            apc is not None
            and apc.halo_b_on()
            and set(self.model.layers) == set(apc.parts["A"] + apc.parts["B"])
            and supports_hit(m, HIT + WIDTH)
        )
        self.sink = DpSink(m, WIDTH, hit=self.hit)
        self.head = DpHead(m, WIDTH, last_idx=self.sink.last_idx)
        self.variants = {}
        try:
            for start in (0, HIT) if self.hit else (0,):
                attention = DpAttention(self.model, self.sink, start)
                self.variants[start] = (attention, self._blocks(attention))
            self.blocks = self.variants[0][1]
            for start in self.variants:
                self._upload((), start)
                self._forward(start)
            ttnn.synchronize_device(self.md)
        except BaseException:
            self.close()
            raise
        m.log(f"AC4K DP4 warmed {len(self.blocks)} layers at starts {list(self.variants)} using resident P weights")

    def _blocks(self, attention):
        blocks = []
        for i in self.model.layers:
            # The step closures must bind to this copy. SP keeps its original
            # position tables, window caches, vision masks and step closures.
            block = copy.copy(self.model.blocks[i])
            block.moe_block = copy.copy(block.moe_block)
            block.moe_block.dp4 = True
            block.fns = block._fns()
            attention.install(block)
            if i in self.engram:
                block.fns["engram_rows"] = self.engram[i].gather
            blocks.append(block)
        return blocks

    def _upload(self, wave, start=0):
        users, lengths, tokens, histories = _inputs(wave, self.backend.m.U, self.model.vocab, start)
        host = ttnn.from_torch(tokens, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.mapper)
        ttnn.copy_host_to_device_tensor(host, self.ids)
        self.sink.update(users, lengths, start)
        self.head.update(lengths)
        for layer in self.engram.values():
            layer.fill(tokens, lengths, histories, start)
        for r, user in enumerate(users):
            if user is not None:
                self.backend._engram(user, histories[r].numpy(), start, start + lengths[r])
        return users

    def _forward(self, start=0):
        attention, blocks = self.variants[start]
        attention.begin()
        state = SimpleNamespace(memo=None)
        h = None
        try:
            h = self.model.embed(None, dev_ids=self.ids)
            for block in blocks:
                self.sink.layer_in(block.layer, h)
                nxt = block(h, 0, state)
                self.model.free(h)
                h = nxt
            self.head.forward(h)
        finally:
            if h is not None:
                self.model.free(h)
            attention.end()

    def capture(self):
        for start in self.variants:
            key = self.hit_key if start else self.key
            if key not in self.traces.traces:
                # The generic P audit uses is_dram(), which also reports the
                # trace command buffer. Use the release's typed allocation
                # audit to check DRAM, L1 and L1_SMALL independently of TRACE.
                ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
                try:
                    rec = self.traces.capture(
                        key, partial(self._upload, (), start), partial(self._forward, start), graph_check=False
                    )
                finally:
                    events = ttnn.graph.end_graph_capture()
                rec.kept = [
                    (block["type"], block["lo"], block["hi"] - block["lo"]) for block in trace_overlap.kept_of(events)
                ]
                if rec.kept:
                    del self.traces.traces[key]
                    self.traces.ttnn.release_trace(self.md, rec.tid)
                    raise RuntimeError(f"DP4 retained temporaries inside its trace: {rec.kept}")
                self._captured[key] = rec
        return self.traces.traces[self.key].tid

    def run(self, wave, *, want_logits):
        start = int(wave[0].start)
        key = self.hit_key if start else self.key
        users = self._upload(wave, start)
        if not self.traces.run(key, lambda: None):
            if self.traces.frozen:
                raise RuntimeError("DP4 prefill was not captured before the P trace set was frozen")
            self._forward(start)
        return self.head.read(users, want_logits)

    def close(self):
        # The caller drained the mesh. A standalone owner can already have
        # retired the full P trace set. Never release a replacement record.
        for key, record in self._captured.items():
            if self.traces.traces.get(key) is record:
                self.traces.ttnn.release_trace(self.md, record.tid)
                del self.traces.traces[key]
        self._captured.clear()
        for attention, blocks in self.variants.values():
            attention.close()
            # Both the step functions and their cached wrappers close
            # over the DP copy. The original SP block owns separate tables.
            for block in blocks:
                block._lean_ov = None
                block.fns.clear()
            blocks.clear()
        self.variants.clear()
        self.head = self.sink = None
        for layer in self.engram.values():
            layer.close()
        self.engram.clear()
