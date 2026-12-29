// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// The leading release covers [150, 150 + first). The reader then
// publishes a whole packet at a time, with a possibly short last one.
// One set bit for each new packet starting at tiles 155..159.
template <uint32_t first, uint32_t packet>
constexpr uint32_t qkv_wait_mask() {
    static_assert(first >= 5 && first < 10 && packet >= 1 && packet <= 5);
    uint32_t mask = 0;
    for (uint32_t j = first - 5; j < 5; j += packet) {
        mask |= 1u << j;
    }
    return mask;
}
