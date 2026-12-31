// SPDX-License-Identifier: Apache-2.0
#pragma once

// Byte offsets within one 8-row, two-head U slab. Join only pairs
// whose prefixes run together before the rotary tails.
constexpr uint32_t head_piece(uint32_t head, bool rotary) { return (head & 1) * 8192 + (rotary ? 7168 : 0); }

constexpr uint32_t pair_offset(uint32_t slot, [[maybe_unused]] uint32_t mt, uint32_t head, bool rotary) {
    return slot * 16384 + head_piece(head, rotary);
}
