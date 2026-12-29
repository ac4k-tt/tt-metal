# SPDX-License-Identifier: Apache-2.0
"""Handoff from the shared Verify trace to a K-specific sampling or greedy tail."""

from functools import partial
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb
from models.demos.blackhole.deepseek_v41_flash.tt.spec_decoder import SpecDecoder, _ctrl_split

from ..draft.mtp import RING
from .graph import TAPS


class SampleRows:
    def __init__(self, md, verify, n):
        u = verify.graph.slots
        if n not in (4, 6):
            raise ValueError("Verify sampling requires four or six rows per slot")

        def output(width):
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, u * n, width]), ttnn.float32, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
            )

        # At K=5 physical and sampler row numbers agree, and LMHead already
        # masks inactive slots. The next Verify cannot run before acceptance.
        self.logits = verify.logits if n == 6 else output(16160)
        # The sampler allocates its BF16 handoff after this object is constructed.
        # Bind it during eager prepare and preserve it for both captured tails.
        self.hidden = None
        self._input = md, verify, u, n
        self.control = ttnn.allocate_tensor_on_device(
            ttnn.Shape([u * n, 32]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        # One slot-index vector for each step. Inactive users must skip
        # Draft's ring update even if their scheduler position is zero.
        self.ring_j = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([u * n]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(n)
        ]

    def _bind(self, hidden):
        md, verify, u, n = self._input
        if hidden is None:
            hidden = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, u * n, 15360]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
            )
        if (
            tuple(hidden.shape) != (1, 1, u * n, 15360)
            or hidden.dtype != ttnn.bfloat16
            or hidden.layout != ttnn.TILE_LAYOUT
            or hidden.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("expected interleaved BF16 draft input")
        self.hidden = hidden
        self.tensors = [
            verify.control,
            verify.logits,
            *(verify.taps[i] for i in TAPS),
            self.logits,
            hidden,
            *self.ring_j,
            self.control,
        ]
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))})
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

        def kernel(name, args, tensors, config):
            return ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name(name)),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid,
                compile_time_args=args,
                common_runtime_args=[t.buffer_address() for t in tensors],
                config=config,
            )

        targets = [verify.control, verify.logits, self.logits, hidden]
        kernels = [
            kernel(
                "sample_rows.cpp",
                [u, n, RING, *_acc(verify.control), *_acc(verify.taps[37]), *_acc(self.ring_j[0])],
                self.tensors,
                ttnn.ReaderConfigDescriptor(),
            ),
            kernel(
                "sample_writer.cpp",
                [u, n, *[arg for t in targets for arg in _acc(t)]],
                targets,
                ttnn.WriterConfigDescriptor(),
            ),
            kernel("sample_cast.cpp", [4], [], cfg),
        ]
        cbs = [
            _cb(grid, 0, 4, 4096, ttnn.float32),
            _cb(grid, 1, 4, 2048, ttnn.bfloat16),
            _cb(grid, 2, 1, 4096, ttnn.float32),
        ]
        if n == 4:
            cbs.append(_cb(grid, 3, 6, 4096, ttnn.float32))
        self.program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def __call__(self, hidden_out=None):
        if self.hidden is None:
            self._bind(hidden_out)
        if hidden_out is not None and self.hidden is not hidden_out:
            raise ValueError("the sampled and greedy traces must share the same Draft input")
        ttnn.generic_op(self.tensors, self.program)
        return self.logits, self.hidden


class DraftHandoff(SpecDecoder):
    """Publish the bonus token and frontier into the shared five-position graph."""

    def __init__(self, model, drafter, n):
        # Empty layers keep the stock tail from updating prev_cs a second time.
        super().__init__(model.md, [], model.dec.embedding, model.weights.head, drafter, n=n)
        self.verify_state = model.ac4k_verify.state
        self.proposals = model.draft.bind_proposals(model.ac4k_verify.draft_packets, model.ac4k_verify.slot_page)
        self.t_keep, self.f_keep = self.proposals.token, self.proposals.frontier
        self.top2 = None
        self.sample_rows = SampleRows(model.md, model.ac4k_verify, n)
        self.ctrl = self.sample_rows.control
        drafter.verify_ring_j = self.sample_rows.ring_j
        self.sources = [model.state.attention[i] for i in (2, 8, 14)]

    def snapshot_states(self):
        return [(a, a.snapshot_state()) for a in self.sources]

    def forward_verify(self):
        self.logits, _ = self.sample_rows(self.hidden_buf)
        return self.logits

    @staticmethod
    def _wm2():
        # History has K+1 rows per slot. Update it here, on the producing
        # width, before the five-position graph reads the shared rings.
        return "0"

    def forward(self):
        logits, hidden = self.sample_rows(getattr(self, "hidden_buf", None))
        tokens, self.pos = _ctrl_split(self.ctrl, self.U * self.n)
        chosen = self.head.sample_global(logits, self.mesh_config, self.ccl)
        packet = self._accept_commit_draft(chosen, tokens, hidden, logits, phase=1)
        self.verify_state.commit_packet(packet)
        return packet

    def forward_tail1(self):
        packet = super().forward_tail1()
        self.verify_state.commit_packet(packet)
        return packet

    def _tail1_fused(self):
        if not self.drafter.uses_control_rows(self.ctrl):
            return super()._tail1_fused()
        from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import b1_glue

        # This handoff has no local layers. The model already owns the
        # two keep buffers, and the proposal graph receives the same values.
        indices, packet = b1_glue(
            self.a_in, self.ctrl, self.force, self.cap, self.U, self.n, self.keff, self.t_keep, self.f_keep
        )
        self.commit(indices)
        self.drafter.write_main_full(self.hidden_buf, self.ctrl)
        self.pack1 = packet
        return packet

    def forward_tail(self):
        # Called by the release's eager prepare pass.
        return self.forward_tail1()

    def forward_tail2(self):
        return self.proposals.forward()

    def capture_acceptance(self, runner):
        """Only width-dependent traces belong to the runner. The model owns the proposal trace."""
        from models.demos.blackhole.deepseek_v41_flash.tt.device_sampler import SamplerTraces

        from ..draft.builder import capture

        # The forward graph owns the indexer, so this tail has no position buckets.
        t = dict(tid_a=None, tid_b=None, tid_s=None, pack_mono=None, pack_b=None)
        runner.tr[None] = t
        try:
            self.forward()
            if runner.sampled:
                self.forward_verify()
                self.forward_tail1()
            self.proposals.forward()
            ttnn.synchronize_device(self.md)
            t["tid"], t["pack_mono"] = capture(self.md, self.forward)
            if runner.sampled:
                t["tid_a"], t["logits"] = capture(self.md, self.forward_verify)
                for masked in (False, True) if runner.mask_on else (False,):
                    sampler = SamplerTraces(self.samp)
                    t["tid_sm" if masked else "tid_s"] = sampler
                    for fast in getattr(self.samp, "variants", (False, True)):
                        body = partial(self.forward_sampler, fast, masked=masked)
                        sampler.tids[fast], _ = capture(self.md, body)
                t["tid_b1"], t["pack_b1"] = capture(self.md, self.forward_tail1)
            self.proposals.capture()
            runner._use(torch.full((runner.B,), runner.max_pos))
        except BaseException:
            runner.release()
            raise
