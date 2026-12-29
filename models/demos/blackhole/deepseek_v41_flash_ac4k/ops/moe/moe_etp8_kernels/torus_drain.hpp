// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "../moe_verify_rows.h"

#include "tt_metal/fabric/hw/inc/noc_addr.h"

// The three axis workers form a local cycle. After the third axis the page is
// fully reduced and goes directly to its original DRAM column.
template <typename Output>
inline void drain_torus_tiles(
    const Output& output, uint32_t first_output, uint32_t stage, uint32_t offset, uint32_t pages,
    uint32_t next_x, uint32_t next_y) {
    constexpr uint32_t packed = get_tile_size(0);
    const uint32_t result = stage + 6;
    if (stage < 2) {
        cb_wait_front(result, pages);
        const uint32_t base = get_read_ptr(result);
        const uint32_t dst = get_write_ptr(stage + 1) + offset * packed;
        noc_async_write(base, safe_get_noc_addr(next_x, next_y, dst, noc_index), pages * packed);
        noc_async_write_barrier();
        noc_semaphore_inc(safe_get_noc_addr(next_x, next_y, get_semaphore(stage + 3), noc_index), 1);
        cb_pop_front(result, pages);
    } else {
        // The whole stripe fits in CB8. Keep every source live until the final fence.
        cb_wait_front(result, offset + pages);
        const uint32_t base = get_read_ptr(result) + offset * packed;
        for (uint32_t i = 0; i < pages; ++i) {
            const auto addr = output.get_noc_addr(first_output + offset + i);
#ifdef MOE_WINDOW_ARG
            constexpr uint32_t window_bytes = packed == 512 ? 512 : 1024;
            for (uint32_t w = 0; w < packed / window_bytes; ++w) {
                (&moe_verify::window())[w].transfer<window_bytes / 2>(
                    [&](uint32_t compact, uint32_t physical, uint32_t bytes) {
                        noc_async_write(base + i * packed + w * window_bytes + compact, addr + physical, bytes);
                    });
            }
#else
            noc_async_write(base + i * packed, addr, packed);
#endif
        }
    }
}
