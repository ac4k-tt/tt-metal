// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace ac4k::prefill {

// Each leader sees the same global count table and local expert order.
// Assign the next nonempty expert to the group with the fewest tile steps,
// breaking ties by group number. Mask only the private counts so that the
// original region offsets and expert weights remain valid for every group.
template <uint32_t Groups, uint32_t Experts, typename Counts, typename Ids>
inline void select_experts(Counts counts, Ids ids, uint32_t group) {
    static_assert(Groups == 2 || Groups == 4);
    constexpr uint32_t step = 32 * (8 / Groups);
    uint32_t loads[Groups] = {};
    for (uint32_t e = 0; e < Experts; ++e) {
        const uint32_t id = ids[e];
        const uint32_t rows = counts[id];
        if (rows == 0) {
            continue;
        }
        uint32_t owner = 0;
        for (uint32_t g = 1; g < Groups; ++g) {
            if (loads[g] < loads[owner]) {
                owner = g;
            }
        }
        loads[owner] += (rows + step - 1) / step;
        if (owner != group) {
            counts[id] = 0;
        }
    }
}

}  // namespace ac4k::prefill
