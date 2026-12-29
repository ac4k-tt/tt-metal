// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace ac4k_verify {

// Prefill and Verify share the interleaved BFP8_B [5120,1792] projection.
// A worker owns one output tile column. Each successive K tile lies seven
// pages later in the same bank (56 columns over 8 banks).
template <uint32_t cb, uint32_t depth>
inline void read_qkv_tiles(uint32_t addr, uint32_t column, uint32_t vc) {
    constexpr uint32_t rows = 160, bytes = 1088, packet = 5;
    static_assert(depth % 20 == 0 && depth <= rows);
    const uint64_t first = get_noc_addr_from_bank_id<true>(column % 8, addr + column / 8 * bytes);
    noc_async_read_one_packet_set_state<true>(first, bytes, vc);
    cb_reserve_back(cb, depth);
    for (uint32_t k = 0; k < rows; k += packet) {
        if (k >= depth && k % 20 == 0) {
            cb_reserve_back(cb, 20);
        }
        const uint32_t dst = get_write_ptr(cb);
        for (uint32_t j = 0; j < packet; ++j) {
            noc_async_read_one_packet_with_state(static_cast<uint32_t>(first) + (k + j) * 7 * bytes, dst + j * bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb, packet);
    }
}

}  // namespace ac4k_verify
