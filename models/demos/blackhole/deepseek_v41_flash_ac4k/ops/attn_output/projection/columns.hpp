// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace wo_columns {
// Eight physical banks interleave the tile columns. Distribute both
// columns of a pair across TP segments feeding the same reducer.
constexpr uint32_t banks = 8;
constexpr uint32_t wo_a(uint32_t lane, uint32_t j) { return 2 * lane + j; }
constexpr uint32_t wo_b(uint32_t bank, uint32_t lane, uint32_t wave, uint32_t j) {
    return 10 * lane + (bank / 2 + 5 - wave) % 5 + 5 * j;
}
constexpr uint32_t logical(uint32_t bank, uint32_t column) { return bank + banks * column; }
}  // namespace wo_columns
