# SPDX-License-Identifier: Apache-2.0
"""Deployment profiles shared by the AC4K service specification and model."""

import os
from dataclasses import dataclass
from types import MappingProxyType

VERIFY_BATCHES = (4, 8, 16)
VERIFY_KS = (3, 5)


def verify_rows(batch):
    """A physical user owns six positions on one of the four TP8 groups."""
    if type(batch) is not int or batch not in VERIFY_BATCHES:
        raise ValueError("Verify requires max_num_seqs=4, 8 or 16")
    return 6 * (batch // 4)


def residual_rows(rows):
    """mHC consumes four-position groups, with three groups in the narrow schedule.

    Residual scratch and the Engram wire share this alignment. Padded
    positions have no user, history or cache entry.
    """
    return 12 if rows == 6 else rows


@dataclass(frozen=True)
class Profile:
    fabric: str
    ep4: bool = False
    recursive_halving: str = "off"
    sp4_prefill: bool = False
    adaptive_prefill: bool = False


FABRICS = MappingProxyType({"mesh": "FABRIC_2D", "torus-x": "FABRIC_2D_TORUS_X", "torus-xy": "FABRIC_2D_TORUS_XY"})

# EP4 requires both wrap links. The alternate recursive-halving paths use Torus-X.
PROFILES = MappingProxyType(
    {
        "ep4": Profile("torus-xy", ep4=True),
        "sp4-prefill": Profile("torus-xy", ep4=True, sp4_prefill=True),
        "adaptive-prefill": Profile("torus-xy", ep4=True, sp4_prefill=True, adaptive_prefill=True),
        "mesh": Profile("mesh"),
        "torus-x": Profile("torus-x"),
        "torus-xy": Profile("torus-xy"),
        "rh-attention": Profile("torus-x", recursive_halving="attention"),
        "rh-moe": Profile("torus-x", recursive_halving="moe"),
        "rh-both": Profile("torus-x", recursive_halving="both"),
    }
)


# P and D share the EP4 router. The released P-only ring splits its rows
# into smaller packets and feeds the first FFN matmul in column order.
# The EP4 block uses whole packets and accepts the normalized local rows.
EP4_PAYLOAD_BYTES = 10304
PREFILL_ENV = MappingProxyType(
    {
        "DSV41_PONE": "1",
        "DSV41_PONE_FABRIC": "0",
        "BRINGUP_FABRIC": FABRICS["torus-xy"],
        "BRINGUP_FABRIC_PAYLOAD": str(EP4_PAYLOAD_BYTES),
        "DS41_FABRIC_PAYLOAD": "auto",
        "DS41_FFN_FEED": "off",
        "DS41_EXPERTS_SRC": "rel7",
        "DS41_EXPERTS_SRC_LAYERS": "0-39",
        "DS41_MOE_IMPL": "block",
        "DS41_OWN_ROWS": "on",
        "DS41_WINDOW_FIRST_HOP": "route",
    }
)


# Ac4kVerify slices the existing Prefill table into its own DP4 x TP8
# device layout. Do not also load the release's independent device copy.
VERIFY_UNUSED_COPY_FLAGS = (
    "DSV41_ATTN_BFP4_ARM",
    "DSV41_ATTN_FRONT",
    "DSV41_ATTN_FRONT_ARM",
    "DSV41_DEV_ENGRAM",
    "DSV41_DRAFT_HEAD_BF16",
    "DSV41_SKINNY_ARM",
    "DSV41_SKINNY_SHARED",
    "DSV41_SKINNY_WOAB",
)


def profile(name: str | None = None) -> Profile:
    """Read the AC4K service profile without changing the official model environment."""
    if name is None:
        name = os.environ.get("DSV41_AC4K_PROFILE", "ep4")
    if name not in PROFILES:
        raise ValueError(f"Unknown DSV41_AC4K_PROFILE={name!r}, expected one of {', '.join(PROFILES)}")
    return PROFILES[name]
