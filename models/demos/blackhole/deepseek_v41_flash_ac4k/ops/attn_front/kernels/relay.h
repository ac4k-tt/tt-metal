// SPDX-License-Identifier: Apache-2.0
#include "chunk.h"
#include "relay_bytes.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

inline void relay(bool left) {
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);
    auto rect = [&](uint32_t addr) {
        return get_noc_multicast_addr(x + (left ? 6 : 3), y + (left ? 3 : 6), x, y, addr);
    };
    const uint32_t bytes = relay_tile_bytes();
    if (!bytes) {
        return;
    }
    const uint32_t flag = get_semaphore(3);
    const uint32_t base = get_write_ptr(22);
    relay_init<false>(rect);
    uint32_t queued = 0;
    for (uint32_t j = 0; j < 5; ++j) {
        for (uint32_t i = j * 32; i < (j + 1) * 32;) {
            uint32_t count = multicast_tiles(i, AF_PUBLISH_H);
#if AF_GATHER_BITMAP
            const uint32_t suffix = h_suffix(left, AF_LEFT_H, AF_TAIL_H);
            if (i >= 160 - suffix) {
                break;
            }
            // A partial last group has a separate word for its
            // NoC0 suffix. Its start is always a release boundary.
            // This sender stops before that word could be needed.
            wait_gather_bitmap(i + count, 0);
#else
            const uint32_t needed = gather_count(i);
            if (needed) {
                auto* arrival = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gather_id(j, i % 32)));
                noc_semaphore_wait(arrival, needed);
            }
#endif
            if (i == 0) {
                DeviceZoneScopedN("AF_GATHER");
            }
            if (i == 128) {
                DeviceZoneScopedN("AF_TAIL");
            }
#if (AF_LEFT_H || AF_TAIL_H) && !AF_GATHER_BITMAP
            // For a multi-group suffix, still observe each arrival at
            // the group boundary. NCRISC alone publishes those tiles.
            if (i >= 160 - h_suffix(left, AF_LEFT_H, AF_TAIL_H)) {
                break;
            }
#endif
            const uint32_t src = base + relay_offset(i, bytes);
            relay_data<false>(src, count, bytes, rect);
            i += count;
            relay_ready<false>(flag, rect(flag), i, queued);
        }
    }
    noc_async_write_barrier();
    {
        DeviceZoneScopedN("AF_FANOUT");
    }
}
