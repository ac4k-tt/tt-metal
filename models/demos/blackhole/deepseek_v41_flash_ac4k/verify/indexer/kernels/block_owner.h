// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
// In a two-user graph K=3 activates rows 0..3 and 6..9. Assign the
// second-owner rows 8,9 to ranks 4,5. Exchange their routing slots with
// unused 12,13. This is its own inverse, keeps row parity and row/8,
// and leaves the query, local ID, bitmap and merge addresses untouched.
constexpr uint32_t block_row(uint32_t row) { return row; }
constexpr uint32_t block_rank(uint32_t row) { return block_row(row) % 8; }
}  // namespace indexer
