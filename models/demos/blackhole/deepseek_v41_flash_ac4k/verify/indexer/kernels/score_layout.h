// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
// CB9 and the first eight words copied to CB24 share a row header.
// The compact LLK stamp holds five page bits and eleven coordinate bits.
// All ranks and slots use the same tag format, including rows for which
// the reader skips trailing sentinel pages. A larger KV allocation alone
// must not change the order of tied candidates on shorter sequences.
constexpr uint32_t separate_tags = 1u << 16;
constexpr uint32_t page_tail(uint32_t word) { return word & 0xffffu; }
constexpr uint32_t page_header(uint32_t tail, uint32_t widest) {
    return tail | (widest > 8 * 32 * 512 ? separate_tags : 0);
}

// A presort worker only reads the first 512 BF16 values of each
// 32x32 source tile. In a dense mailbox the 512 padding values vanish.
#ifdef DENSE_SCORES
constexpr uint32_t score_stride = 1024;
#else
constexpr uint32_t score_stride = 2048;
#endif
constexpr uint32_t score_offset(uint32_t column) { return (column / 512) * score_stride + (column % 512) * 2; }

// The link reads one page of up to 2,048 BF16 values in logical order.
// Offsets are in columns on input and bytes on the transfer interface.
template <class Issue>
inline void read_score_page(uint32_t off, uint32_t bytes, Issue issue) {
    if constexpr (score_stride == 1024) {
        issue(score_offset(off), 0, bytes);
    } else {
        for (uint32_t b = 0; b < bytes; b += 1024) {
            const uint32_t n = bytes - b;
            issue(score_offset(off + b / 2), b, n < 1024 ? n : 1024);
        }
    }
}
}  // namespace indexer
