// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace splitk {
constexpr uint32_t local_experts = 96;
constexpr uint32_t routed_slots = 6;

// All TP ranks of an EP group make the same plan from their own column's dispatch
// output. Each entry retains both the dispatch row and its original top-6 slot.
struct RoutePlan {
    // Each local copy is armed separately for every expert. A writes bank bits to
    // the panel core, and the panel core publishes its bit to every Down worker.
    uint32_t ready[STREAM_EXPERTS][10];
    uint32_t active_count;
    uint32_t hit_count;
    uint32_t offsets[local_experts + 1];
    uint32_t active_ids[local_experts];
};
constexpr uint32_t route_words = 2 + local_experts + 1 + local_experts;
static_assert(sizeof(RoutePlan) == (10 * STREAM_EXPERTS + route_words) * sizeof(uint32_t));

inline uint32_t source_row(uint32_t hit) { return hit >> 3; }
inline uint32_t source_slot(uint32_t hit) { return hit & 7; }

}  // namespace splitk
