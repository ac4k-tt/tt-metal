# SPDX-License-Identifier: Apache-2.0
"""EP32 Down projection, on-chip gate weighting and ordered return to the origin."""

from .gather import gather_activations
from .layout import DownReturnConfig, ExpertPlacement, prepare_layout
from .program import allocate_outputs, down_return
from .workspace import Ep32Workspace

__all__ = [
    "Ep32Workspace",
    "DownReturnConfig",
    "ExpertPlacement",
    "prepare_layout",
    "gather_activations",
    "allocate_outputs",
    "down_return",
]
