// SPDX-License-Identifier: Apache-2.0
#pragma once

// Control row 1: mask, reserved, slot descriptors (n_valid in the low byte), then IDs in physical slot
// order. Row 2 has the same order for positions. Work only on local copies.
// Forward compaction is safe: a destination never overtakes its source.
template <uint32_t T, bool CopyIds, bool CopyPos = false>
inline void decode_slots(volatile tt_l1_ptr uint32_t* h, volatile tt_l1_ptr uint32_t* pos = nullptr) {
    static_assert(T == 6 || T == 12 || T == 24);
    uint32_t live = 0;
    const uint32_t mask = h[2];
#pragma GCC unroll 4
    for (uint32_t u = 0; u < T / 6; ++u) {
        const uint32_t n = h[4 + u] & 255;
        const uint32_t count = (mask & (1u << u)) && n <= 6 ? n : 0;
        if constexpr (CopyPos)
            h[4 + u] = (live << 8) | count;
        if constexpr (CopyIds) {
            if (live != 6 * u) {
                for (uint32_t j = 0; j < count; ++j) {
                    h[8 + live + j] = h[8 + 6 * u + j];
                    if constexpr (CopyPos)
                        pos[8 + live + j] = pos[8 + 6 * u + j];
                }
            }
        }
        live += count;
    }
    h[3] = live;
}

template <uint32_t T>
inline void publish_rows(volatile tt_l1_ptr uint32_t* h, volatile tt_l1_ptr uint32_t* map) {
    uint32_t row = 0;
    for (uint32_t u = 0; u < T / 6; ++u) {
        for (uint32_t j = 0; j < (h[4 + u] & 255); ++j) map[row++] = 6 * u + j;
    }
    while (row < T) map[row++] = 0xffffffffu;
}
