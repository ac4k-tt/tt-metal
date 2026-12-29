// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace engram {
// A stream has 40 lanes. Either combine its two 4x5 multicast rectangles
// into one 4x10 rectangle or keep both to isolate the placement change.
// Use the actual NoC coordinates, even when logical workers are contiguous.
template <bool tall, bool combine>
struct GateRoutes {
    static_assert(!combine || tall);
    static constexpr uint32_t columns = combine ? 4 : 8;
    static constexpr uint32_t height = 40 / columns;

    static constexpr uint32_t lane(uint32_t col, uint32_t row = 0) {
        return tall ? (col / 4) * 20 + (col % 4) + 4 * row : col + 8 * row;
    }

    template <typename Coord>
    static inline bool contiguous(Coord at) {
        bool valid = true;
        for (uint32_t col = 0; col < columns; ++col) {
            const uint32_t first = at(lane(col));
            for (uint32_t row = 1; row < height; ++row) valid &= at(lane(col, row)) == first + row * 256;
        }
        return valid;
    }

    template <typename Coord>
    static inline uint32_t width(Coord at) {
        bool wide = true;
        for (uint32_t col = 0; col < columns; ++col) {
            const uint32_t first = at(lane(col & ~3u));
            wide &= at(lane(col)) == first + (col & 3);
        }
        return wide ? 4 : 1;
    }
};
}  // namespace engram
