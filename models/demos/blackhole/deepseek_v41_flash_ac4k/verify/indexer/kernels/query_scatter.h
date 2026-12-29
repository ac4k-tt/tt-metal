// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// CB17 is immutable after publication. Both RISCs can wait for a pair
// independently, then scatter disjoint columns before releasing the gate.
template <uint32_t offset, class Output>
inline void scatter_query(const Output& out, uint32_t rows, uint32_t worker) {
    const uint32_t hrow = (worker >> 4) * 1024 + (worker & 15) * 32;
    // The weight reader still services CB1 during the first pair.
    // Its peer publishes both tiles, then both writers share pair 2.
    constexpr uint32_t start = offset;
    for (uint32_t pair = start; pair < 2; ++pair) {
        cb_wait_front(17, 2 * (pair + 1));
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t row = i + worker % rows < rows ? i + worker % rows : i + worker % rows - rows;
            const uint32_t off = (row >> 4) * 1024 + (row & 15) * 32;
            const uint32_t width = pair ? 1 : 2;
            for (uint32_t d = 2 * pair + offset; d < 2 * pair + offset + width; ++d) {
                const uint32_t ptr = get_read_ptr(17) + 2048 * d + off;
                const uint64_t target = out.get_noc_addr(row * 4 + d, hrow);
                noc_async_write_one_packet(ptr, target, 32);
                noc_async_write_one_packet(ptr + 512, target + 512, 32);
            }
        }
        if (!pair) {
            // Both schedules publish 64 tiles across all 32 workers.
            // The gate worker alone owns this instance of semaphore 2.
            noc_async_write_barrier();
            const auto gate = safe_get_noc_addr(
                get_arg_val<uint32_t>(1 + 2 * offset), get_arg_val<uint32_t>(2 + 2 * offset), get_semaphore(2));
            noc_semaphore_inc(gate, 2);
            noc_async_atomic_barrier();
        }
    }
}
