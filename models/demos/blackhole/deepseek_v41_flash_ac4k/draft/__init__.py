# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Model-owned proposal graph and fixed DSpark geometry."""

BLOCK = 5  # dspark_block_size
NOISE_ID = 128799
N_ROUTED, TOPK = 128, 3
RING = 160  # 128 + margin (k <= 5 needs 133)
L_D = 192  # ring 160 + 32 block slots (k_chunk 64)
