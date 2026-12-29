// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace dspark {

// Send both parts of a publication through the data write buffer. A
// semaphore multicast would use a separate register command buffer.
// Complete each linked pair before reserving a different rectangle.
template <uint32_t Bytes>
inline void publish(uint32_t src, uint32_t dst, uint32_t signal, uint32_t rects, uint32_t first) {
    static_assert(Bytes > 0 && Bytes <= NOC_MAX_BURST_SIZE);
    for (uint32_t i = 0; i < rects; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(first + i);
        const uint32_t x0 = xy & 255, y0 = (xy >> 8) & 255, x1 = (xy >> 16) & 255, y1 = xy >> 24;
        const uint32_t n = (x1 + 1 - x0) * (y1 + 1 - y0);
        if (n == 1) {
            noc_async_write<Bytes>(src, get_noc_addr(x0, y0, dst), Bytes);
            noc_async_write<4>(signal, get_noc_addr(x0, y0, signal), 4);
        } else {
            auto route = [&](uint32_t addr) {
                return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                      : get_noc_multicast_addr(x1, y1, x0, y0, addr);
            };
            noc_async_write_multicast<Bytes>(src, route(dst), Bytes, n, true);
            noc_async_write_multicast<4>(signal, route(signal), 4, n, false);
        }
        noc_async_write_barrier();
    }
}

}  // namespace dspark
