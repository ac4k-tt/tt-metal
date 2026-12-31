// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "route_plan.h"

namespace splitk {
constexpr uint32_t packet_rows = 6;
constexpr uint32_t packet_slots = packet_rows * routed_slots;
constexpr uint32_t record_words = 16;
constexpr uint32_t h8_rows = 8;

// Each worker owns this exact layout in L1. The stream uses separate ready words for
// each H8 group; hits follow the RoutePlan and retain their original (row, slot).
template <uint32_t Rows, uint32_t Stride, bool ClearLive = false, uint32_t Slots = routed_slots>
inline void build_plan(volatile RoutePlan* plan, const volatile uint16_t* records, uint32_t first_expert) {
    uint16_t counts[local_experts] = {}, cursor[local_experts];
    for (uint32_t row = 0; row < Rows; ++row) {
        for (uint32_t slot = 0; slot < Slots; ++slot) {
            const uint32_t local = uint32_t(records[row * Stride + slot]) - first_expert;
            if (local < local_experts) ++counts[local];
        }
    }
    uint32_t active = 0, hits = 0, batches = 0;
    for (uint32_t e = 0; e < local_experts; ++e) {
        plan->offsets[e] = cursor[e] = hits;
        hits += counts[e];
        if (counts[e]) {
            plan->active_ids[active++] = e;
            if constexpr (ClearLive) batches += (counts[e] + h8_rows - 1) / h8_rows;
        }
    }
    // Expert readers only address ready words by this invocation's H8 sequence.
    // A later invocation with more hits clears its larger range before the first reader starts.
    static_assert(!ClearLive || STREAM_EXPERTS >= (Rows * Slots + 7 * local_experts) / h8_rows);
    for (uint32_t group = 0; group < (ClearLive ? batches : STREAM_EXPERTS); ++group) {
        for (uint32_t i = 0; i < 10; ++i) {
            plan->ready[group][i] = 0;
        }
    }
    plan->offsets[local_experts] = plan->hit_count = hits;
    auto* out = reinterpret_cast<volatile uint32_t*>(plan + 1);
    for (uint32_t row = 0; row < Rows; ++row) {
        for (uint32_t slot = 0; slot < Slots; ++slot) {
            const uint32_t local = uint32_t(records[row * Stride + slot]) - first_expert;
            if (local < local_experts) out[cursor[local]++] = (row << 3) | slot;
        }
    }
    plan->active_count = active;
}
inline void make_packet_plan(volatile RoutePlan* plan, const volatile uint16_t* records, uint32_t first_expert) {
    build_plan<packet_rows, record_words>(plan, records, first_expert);
}
}  // namespace splitk
