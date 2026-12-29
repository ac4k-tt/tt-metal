// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// Read one 32-column slice from a remote CB4. Five disjoint packs per
// worker, each [mt, 2, 2, 8, 16] BF16. Fill only the rows that exist.
template <uint32_t mt>
inline void read_packed_column(uint32_t xy, uint32_t base, uint32_t j, uint32_t dst) {
    static_assert(mt == 2 || mt == 3);
    const uint32_t src = base + ((j / 2) * mt * 2 + (j & 1)) * 512;
    noc_async_read_one_packet_set_state(get_noc_addr(xy & 255, xy >> 8, src), 256);
#pragma GCC unroll 3
    for (uint32_t m = 0; m < mt; ++m) {
        const uint32_t face = dst + (m / 2) * 1024 + (m & 1) * 256;
        noc_async_read_one_packet_with_state(src + m * 1024, face);
        noc_async_read_one_packet_with_state(src + m * 1024 + 256, face + 512);
    }
    if constexpr (mt == 3) {
        // B16 retains full 32-row packets. Do not ship unrelated L1 bytes.
        static_assert(MEM_ZEROS_SIZE >= 256);
        noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), dst + 1280, 256);
        noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), dst + 1792, 256);
    }
}
