// SPDX-License-Identifier: Apache-2.0
#pragma once

// CB9 remains resident for the whole program. After Top2048 all five RISCs
// on the picker can work on the same immutable CB17. Scalar updates use
// independent planes to prevent conflicting writes to the same word.
#include "bitmap_words.h"

template <uint32_t lane>
inline void build_bitmap(BitmapPtr meta) {
    static_assert(lane < planes);
    const uint32_t blocks = meta[2];
    auto* all = reinterpret_cast<BitmapPtr>(meta[4]);
    auto* dst = all;
    auto* ids = reinterpret_cast<BitmapPtr>(meta[6]);
    if constexpr (lane == 0)
        meta[7] = 1;
    else
        while (!meta[7]) {
            asm volatile("fence" ::: "memory");
        }

    // Start on a multiple of four indices. Slice sizes differ by at most four.
    constexpr uint32_t begin = lane * 2048 / (4 * planes) * 4;
    constexpr uint32_t end = (lane + 1) * 2048 / (4 * planes) * 4;
    for (uint32_t i = begin; i < end; i += 4) {
        const uint32_t a = ids[i], b = ids[i + 1], c = ids[i + 2], d = ids[i + 3];
        put_block(dst, a, blocks);
        put_block(dst, b, blocks);
        put_block(dst, c, blocks);
        put_block(dst, d, blocks);
    }
    asm volatile("fence" ::: "memory");
    meta[16 + lane] = 1;
    if constexpr (lane == 0)
        for (uint32_t i = 1; i < planes; ++i)
            while (!meta[16 + i]) {
                asm volatile("fence" ::: "memory");
            }
}
