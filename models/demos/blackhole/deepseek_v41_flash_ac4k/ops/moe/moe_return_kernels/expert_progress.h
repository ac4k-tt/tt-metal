// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace moe_return {
constexpr bool ready(uint32_t completed, uint32_t target) {
    // Four sender acknowledgments limit the in-flight distance to one plan of at most 96 experts.
    return static_cast<int32_t>(completed - target) >= 0;
}

template <typename Plan>
inline uint32_t ordinal_for_hit(const Plan& plan, uint32_t hit, uint32_t ordinal) {
    while (hit >= plan.offsets[plan.active_ids[ordinal] + 1]) ++ordinal;
    return ordinal;
}
}  // namespace moe_return
