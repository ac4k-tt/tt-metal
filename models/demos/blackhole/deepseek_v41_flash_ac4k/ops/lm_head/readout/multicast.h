// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// Rectangles contain only translated destinations. The local row is already
// present on the sender, which is excluded by a non-loopback multicast.
template <bool semaphore = false>
inline void send_rectangle(uint32_t rect, bool contains_sender, uint32_t src, uint32_t dst, uint32_t bytes) {
    const uint32_t x0 = rect & 255, y0 = (rect >> 8) & 255;
    const uint32_t x1 = (rect >> 16) & 255, y1 = rect >> 24;
    const uint32_t n = (x1 - x0 + 1) * (y1 - y0 + 1);
    if (n == 1) {
        if (!contains_sender) {
            noc_async_write_one_packet(src, get_noc_addr(x0, y0, dst), bytes);
        }
    } else {
        const auto address =
            noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, dst) : get_noc_multicast_addr(x1, y1, x0, y0, dst);
        const uint32_t targets = n - uint32_t(contains_sender);
        if constexpr (semaphore) {
            noc_semaphore_set_multicast(src, address, targets);
        } else {
            noc_async_write_multicast(src, address, bytes, targets);
        }
    }
}
