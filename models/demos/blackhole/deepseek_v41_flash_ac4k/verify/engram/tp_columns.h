// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace engram {
// The transport's local candidate is found by lane. Only projection
// workers may override the page order within a contiguous rank.
inline constexpr uint32_t logical_block(uint32_t rank, uint32_t page) { return 25u * rank + page; }
}  // namespace engram
