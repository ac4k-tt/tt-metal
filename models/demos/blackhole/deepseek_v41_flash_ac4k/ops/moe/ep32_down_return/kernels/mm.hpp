// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"
namespace flow {
constexpr uint32_t tiles = 72, panel = tiles * 8;
template <bool weights>
struct Broadcast {
    static constexpr uint32_t count = weights ? lanes - 1 : 9, id = weights ? 0 : 2;
    const uint32_t ready = get_semaphore(id), done = get_semaphore(id + 1);
    const uint32_t ticket = get_write_ptr(scratch) + (weights ? 0 : 16);
    const uint32_t x = get_arg_val<uint32_t>(weights ? 6 : 2), y = get_arg_val<uint32_t>(weights ? 3 : 9);
    const bool sender = get_arg_val<uint32_t>(2) == x && get_arg_val<uint32_t>(3) == y;
    uint32_t tag = 0;
    inline void get() {
        noc_semaphore_inc(get_noc_addr(x, y, ready), 1);
        wait(done, ++tag);
    }
    inline void send(uint32_t base, uint32_t bytes) {
        uint32_t x0 = weights ? get_arg_val<uint32_t>(4) : x, x1 = weights ? get_arg_val<uint32_t>(5) : x;
        uint32_t y0 = weights ? y : get_arg_val<uint32_t>(7), y1 = weights ? y : get_arg_val<uint32_t>(8);
        auto target = [&](uint32_t a) {
            return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, a)
                                  : get_noc_multicast_addr(x1, y1, x0, y0, a);
        };
        wait(ready, ++tag * count);
        *ptr(ticket) = tag;
        noc_async_write_multicast(base, target(base), bytes, count, true);
        noc_semaphore_set_multicast(ticket, target(done), count);
        noc_async_write_barrier();
    }
};
}  // namespace flow
