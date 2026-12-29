# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.blackhole.deepseek_v41_flash.tt import prefill_handoff as _tt

from .model import DSV41PrefillModel


class GenPrefillModel(_tt.GenPrefillModel, DSV41PrefillModel):
    pass
