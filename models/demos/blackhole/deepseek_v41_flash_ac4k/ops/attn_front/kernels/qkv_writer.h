// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chunk.h"
#include "valid.h"
#include "qkv_output.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

inline void qkv_writer() {
    static_assert(
        !AF_PUBLISH_H ||
        (AF_ROWS == 24 && AF_STREAM_FIRST && (AF_PUBLISH_H == 5 || AF_PUBLISH_H == 10 || AF_PUBLISH_H == 20)));
    cb_wait_front(18, 1);
    const uint32_t live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(18));
    constexpr bool compact = false;
    const bool restore = compact;
    if (!live || restore) {
        // Idle groups publish a clear tile. The fallback scatter needs
        // its gaps cleared here, while PACK writes the entire tile.
        Noc noc;
        experimental::CB result(10);
        result.reserve_back(1);
        noc.async_write_zeros(result, 2048);
        noc.write_zeros_l1_barrier();
        if (!live) {
            result.push_back(1);
            qkv_ready();
        }
    } else if constexpr (AF_ROWS == 12) {
        Noc noc;
        experimental::CB result(10);
        noc.async_write_zeros(result, 1024, {.offset_bytes = 1024});
        noc.write_zeros_l1_barrier();
    }
    cb_reserve_back(22, 160);
    for (uint32_t i = 0; i < 160;) {
        const uint32_t count = multicast_tiles(i, AF_PUBLISH_H);
        i += count;
#if AF_DIRECT_READY
        if (i > 160 - AF_DIRECT_READY) {
            // A later sender can finish first. Publish only a complete
            // group of five, in the same K order as the relay path.
            wait_direct_h(i - count, i, [](uint32_t id) {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)), 1);
            });
        } else
#endif
        {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), i);
        }
        // The longer publication list occupies up to words 170..205, after
        // UNPACK_END. Do not overwrite the tail weight clocks at 108.
        cb_push_back(22, count);
    }
    // Direct tiles are already bound to the output shard. The writer
    // has no local consumer. Firmware joins PACK before notifying dispatch.
}
