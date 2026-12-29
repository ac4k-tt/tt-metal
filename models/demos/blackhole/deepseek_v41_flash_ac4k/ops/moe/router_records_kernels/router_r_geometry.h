// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace route_projection {
constexpr uint32_t rows = 3;
static_assert(rows >= 1 && rows <= 4);
constexpr uint32_t expert_blocks = 12;
constexpr uint32_t panels = expert_blocks / rows;
constexpr uint32_t first_tail = expert_blocks - rows;
constexpr uint32_t k_slice_arg = 28 + 2 * (rows - 1);

inline constexpr bool is_topk_helper(uint32_t group) {
    // The twelve Q owners and the original two sets of twelve R helpers
    // each scan the same four expert blocks for their row for every projection geometry.
    return rows <= 3 || group < 3;
}
}  // namespace route_projection
