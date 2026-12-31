// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace engram {
// Nine FP32 vectors occupy five complete face-row pairs. Align records
// to 256 bytes, even when a record spans two contiguous CB9 pages.
template <uint32_t columns, uint32_t stride>
struct RootBlock {
    static constexpr uint32_t width = columns;
    static constexpr uint32_t vector_stride = stride;
    static constexpr uint32_t pages = (columns * stride + 31) / 32;
    static_assert(columns > 0 && stride >= 10 && stride % 2 == 0 && pages <= 7);
    static constexpr uint32_t vector(uint32_t col) {
        // DST tile zero retains the running FP32 sums.
        return 32 + col * stride;
    }
};

template <uint32_t columns, uint32_t stride>
struct RootBatch : RootBlock<columns, stride> {
    static_assert(columns == 10 || columns == 20);
    static constexpr uint32_t pages = RootBlock<columns, stride>::pages;
    static constexpr uint32_t total = 40 / columns * pages;
    static constexpr uint32_t byte_offset(uint32_t lane) {
        return lane / columns * (pages * 4096) + lane % columns * (stride * 128);
    }
};

// Keep CB9 pushes and cumulative waits on a uniform page pitch. Copy
// only the occupied pages of each group into DST. Senders always write
// one contiguous record, even when it spans two pages within a group.
template <uint32_t A, uint32_t B, uint32_t C, uint32_t D>
struct RootCuts {
    static_assert(A && B && C && D && A + B + C + D == 40);
    static constexpr uint32_t vector_stride = 10;
    static constexpr uint32_t count(uint32_t i) { return i == 0 ? A : i == 1 ? B : i == 2 ? C : D; }
    static constexpr uint32_t start(uint32_t i) { return i == 0 ? 0 : i == 1 ? A : i == 2 ? A + B : A + B + C; }
    static constexpr uint32_t group(uint32_t lane) {
        return uint32_t(lane >= A) + uint32_t(lane >= A + B) + uint32_t(lane >= A + B + C);
    }
    template <uint32_t I>
    using Block = RootBlock<count(I), vector_stride>;
    static constexpr uint32_t largest_ab = A > B ? A : B;
    static constexpr uint32_t largest_cd = C > D ? C : D;
    static constexpr uint32_t max_count = largest_ab > largest_cd ? largest_ab : largest_cd;
    static constexpr uint32_t pages = RootBlock<max_count, vector_stride>::pages;
    static constexpr uint32_t total = 4 * pages;
    static_assert(pages <= 5);
    static constexpr uint32_t byte_offset(uint32_t lane) {
        const uint32_t i = group(lane);
        return i * pages * 4096 + (lane - start(i)) * vector_stride * 128;
    }
};

using RootLayout = RootBatch<10, 16>;
}  // namespace engram
