// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "route_plan.h"

namespace splitk {
constexpr uint32_t owner_rows = 48;
constexpr uint32_t max_owner_hits = owner_rows * routed_slots;

// Native plan hits now index this additional suffix. The return plan retains all source hits.
struct SlotScatter {
    uint32_t enabled;
    uint32_t offsets[max_owner_hits + 1];
    uint32_t hits[max_owner_hits];
};
struct ShareScratch {
    uint16_t original[max_owner_hits], group[max_owner_hits], cursor[max_owner_hits];
};

inline volatile SlotScatter* slot_scatter(volatile RoutePlan* plan) {
    return reinterpret_cast<volatile SlotScatter*>(reinterpret_cast<volatile uint32_t*>(plan + 1) + max_owner_hits);
}

// An actual expert ID and a proved source-X equality are both required.
// Every original (row,slot) is associated with exactly one computed unweighted BF16 vector.
inline void share_rows(volatile RoutePlan* plan, const volatile uint32_t* aliases, ShareScratch& scratch) {
    auto* scatter = slot_scatter(plan);
    auto* hits = reinterpret_cast<volatile uint32_t*>(plan + 1);
    scatter->enabled = 1;
    const uint32_t count = plan->hit_count;
    for (uint32_t i = 0; i < count; ++i) scratch.original[i] = hits[i];
    uint32_t unique = 0;
    uint16_t group[owner_rows] = {};
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        const uint32_t previous_groups = unique;
        const uint32_t start = plan->offsets[expert], end = plan->offsets[expert + 1];
        plan->offsets[expert] = unique;
        for (uint32_t i = start; i < end; ++i) {
            const uint32_t hit = scratch.original[i];
            const uint32_t row = aliases[source_row(hit) * 8];
            uint32_t g = group[row];
            // IDs grow monotonically across experts. Only this expert's IDs exceed previous_groups.
            if (g <= previous_groups) {
                g = group[row] = ++unique;
                hits[g - 1] = hit;
                scatter->offsets[g] = 0;
            }
            scratch.group[i] = g - 1;
            ++scatter->offsets[g];
        }
    }
    plan->offsets[local_experts] = plan->hit_count = unique;
    scatter->offsets[0] = 0;
    for (uint32_t i = 0; i < unique; ++i) {
        scratch.cursor[i] = scatter->offsets[i];
        scatter->offsets[i+1] += scatter->offsets[i];
    }
    for (uint32_t i = 0; i < count; ++i) scatter->hits[scratch.cursor[scratch.group[i]]++] = scratch.original[i];
}
}  // namespace splitk
