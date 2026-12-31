// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

namespace {
struct Winner {
    uint32_t value, index;
    uint32_t current = 0x00800000u;  // -infinity
    inline void add(uint32_t x, uint32_t column) {
        // Increasing key for signed IEEE values. Signed zeros have the
        // same key. The first NaN retains argmax priority.
        const uint32_t sign = x >> 31;
        const uint32_t order = (x ^ ((0u - sign) | 0x80000000u)) + sign;
        const uint32_t key = (x & 0x7fffffffu) > 0x7f800000u ? 0xffffffffu : order;
        if (key > current) {
            current = key;
            value = x;
            index = column;
        }
    }
};
}  // namespace

template <uint32_t begin, uint32_t end, uint32_t users>
inline void scan_tiles(experimental::CB& scores, Winner (&best)[users], uint32_t first) {
    for (uint32_t j = begin; j < end; ++j) {
        scores.wait_front(1);
        const auto* tile = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scores.get_read_ptr());
        for (uint32_t u = 0; u < users; ++u) {
            for (uint32_t f = 0; f < 2; ++f) {
                const auto* v = tile + f * 256 + u * 16;
                const uint32_t col = 32 * (first + j) + f * 16;
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 16; ++i) {
                    best[u].add(v[i], col + i);
                }
            }
        }
        scores.pop_front(1);
    }
}
