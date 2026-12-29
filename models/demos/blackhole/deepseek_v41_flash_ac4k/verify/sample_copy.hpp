// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace sample_rows {
constexpr uint32_t workers = 120;
constexpr uint32_t columns = 160;
constexpr uint32_t vocab_columns = 505;
constexpr uint32_t tiles = 3 * columns / workers;
static_assert(tiles * workers == 480);

inline uint32_t worker() { return get_absolute_logical_y() * 12 + get_absolute_logical_x(); }

constexpr uint32_t face(uint32_t row, uint32_t half) { return (row / 16 * 2 + half) * 1024 + (row % 16) * 64; }

// Each active slot occupies six physical rows. The only six-row span
// crossing a face starts at row 12. Four-row destinations never cross.
template <uint32_t Slots, uint32_t N>
inline void gather(uint64_t src, uint32_t dst, uint32_t mask) {
    static_assert((Slots == 1 || Slots == 2 || Slots == 4) && (N == 4 || N == 6));
    for (uint32_t u = 0; u < Slots; ++u) {
        if (!(mask & (1u << u))) {
            continue;
        }
        const uint32_t n = N == 6 && u == 2 ? 4 : N;
        for (uint32_t half = 0; half < 2; ++half) {
            noc_async_read_one_packet(src + face(6 * u, half), dst + face(N * u, half), 64 * n);
            if (n < N) {
                noc_async_read_one_packet(src + face(6 * u + n, half), dst + face(N * u + n, half), 64 * (N - n));
            }
        }
    }
}
}  // namespace sample_rows
