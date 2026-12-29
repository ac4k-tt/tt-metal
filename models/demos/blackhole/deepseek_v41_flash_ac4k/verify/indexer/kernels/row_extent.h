// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
// A slot still produces all four or six physical rows for the shared
// score/reduce protocol. Padded rows can see at most the last live key.
template <typename Slot>
inline uint32_t visible_rows(Slot slot) {
    const uint32_t limit = slot[5];
    return slot[0] ? (limit ? limit : slot[1]) : 0;
}

constexpr uint32_t row_end(uint32_t start, uint32_t row, uint32_t live) {
    return start + (row < live ? row + 1 : live);
}

// The scorer reuses the slot header for its fixed eight-word message.
// The start is a zero-based position in a context of at most 2^20 rows.
constexpr uint32_t score_start_bits = 20;
constexpr uint32_t score_span(uint32_t start, uint32_t limit) { return start | (limit << score_start_bits); }
constexpr uint32_t score_start(uint32_t span) { return span & ((1u << score_start_bits) - 1); }
constexpr uint32_t score_rows(uint32_t span, uint32_t width) {
    const uint32_t limit = span >> score_start_bits;
    return limit ? limit : width;
}
}  // namespace indexer
