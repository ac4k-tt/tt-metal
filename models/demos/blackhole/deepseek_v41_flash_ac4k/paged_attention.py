# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.blackhole.deepseek_v41_flash.tt import paged_attention as _tt

from .attention import DSV41Attention, DSV41CompressedAttention


class DSV41PagedAttention(_tt.DSV41PagedAttention, DSV41Attention):
    pass


class DSV41PagedCompressedAttention(_tt.DSV41PagedCompressedAttention, DSV41CompressedAttention):
    pass
