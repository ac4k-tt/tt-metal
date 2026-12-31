// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace dsv41::moe {
constexpr uint32_t rows = 12;
constexpr uint32_t slots = 6;
constexpr uint32_t field_bytes = slots * sizeof(uint16_t);
constexpr uint32_t score_word = 8;
constexpr uint32_t row_bytes = 16 * sizeof(uint16_t);
constexpr uint32_t field_offset(uint32_t row, bool scores) {
    return row * row_bytes + (scores ? score_word * sizeof(uint16_t) : 0);
}
}  // namespace dsv41::moe
