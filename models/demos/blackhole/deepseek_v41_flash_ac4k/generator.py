# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.blackhole.deepseek_v41_flash.tt import generator as _tt


class Generator(_tt.Generator):
    def enable_spec(self, k=None):
        """Build the speculative runner(s) for the mode of ``self.spec_choice`` (set by the demo) or, without one, the default of this batch size (``tt.spec_policy.resolve``: adaptive per
        batch size, DSV41_SPEC* variables override). ``k`` (legacy argument) is only used when the choice is a fixed k. The model must have been built with DSV41_RING_ROWS=288
        (``tt.common.create_tt_model`` / ``reconfigure_tt_model`` apply it from the same resolution)."""
        from models.demos.blackhole.deepseek_v41_flash.tt import spec_policy

        from .spec_model import AdaptiveSpec, SpecRunner

        choice = getattr(self, "spec_choice", None) or spec_policy.resolve(
            self.m.U * self.mesh_device.shape[0], self.mesh_device.shape[0], self.m.max_ctx
        )
        assert choice.on or k, "enable_spec: the spec mode of this batch size is plain"
        if choice.mode == "adaptive":  # adaptive verification length: one resident traced runner per candidate k
            self.spec = AdaptiveSpec(self.m, choice.ks)
        else:
            self.spec = SpecRunner(self.m, choice.k if choice.on else k)
        return self.spec
