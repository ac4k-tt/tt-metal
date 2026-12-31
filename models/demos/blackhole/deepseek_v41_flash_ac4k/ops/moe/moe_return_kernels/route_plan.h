// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace splitk {
constexpr uint32_t local_experts = 96;
constexpr uint32_t routed_slots = 6;

// Public 195-word route header published by H8 owner_prepare before the (row, slot) hits.
struct RoutePlan {
    uint32_t active_count;
    uint32_t hit_count;
    uint32_t offsets[local_experts + 1];
    uint32_t active_ids[local_experts];
};
static_assert(sizeof(RoutePlan) == (2 + local_experts + 1 + local_experts) * sizeof(uint32_t));

inline uint32_t source_row(uint32_t hit) { return hit >> 3; }
inline uint32_t source_slot(uint32_t hit) { return hit & 7; }
}  // namespace splitk
