// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "project.hpp"

namespace project {
constexpr auto xs = TensorAccessorArgs<6>();
constexpr auto ns = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
constexpr auto ws = TensorAccessorArgs<ns.next_compile_time_args_offset()>();
constexpr auto ys = TensorAccessorArgs<ws.next_compile_time_args_offset()>();
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t addr) { return reinterpret_cast<Words>(addr); }

// Each column and each row group has one sender. The first semaphore
// counts remote CB credits. The second one publishes the completed panel.
template <bool weight>
struct Broadcast {
    static constexpr uint32_t count = weight ? lanes - 1 : height - 1;
    static constexpr uint32_t id = weight ? 0 : 2;
    const uint32_t ready = get_semaphore(id);
    const uint32_t done = get_semaphore(id + 1);
    const uint32_t ticket = get_write_ptr(tmp) + (weight ? 0 : 16);
    const uint32_t src_x = get_arg_val<uint32_t>(weight ? 6 : 2);
    const uint32_t src_y = get_arg_val<uint32_t>(weight ? 3 : 9);
    const bool sender = get_arg_val<uint32_t>(2) == src_x && get_arg_val<uint32_t>(3) == src_y;
    uint32_t tag = 0;

    inline uint64_t range(uint32_t p) const {
        uint32_t x0 = weight ? get_arg_val<uint32_t>(4) : src_x;
        uint32_t x1 = weight ? get_arg_val<uint32_t>(5) : src_x;
        uint32_t y0 = weight ? src_y : get_arg_val<uint32_t>(7);
        uint32_t y1 = weight ? src_y : get_arg_val<uint32_t>(8);
        if (noc_index == 0) {
            return get_noc_multicast_addr(x0, y0, x1, y1, p);
        }
        return get_noc_multicast_addr(x1, y1, x0, y0, p);
    }

    inline void receive() {
        noc_semaphore_inc(get_noc_addr(src_x, src_y, ready), 1);
        noc_semaphore_wait_min(ptr(done), ++tag);
    }

    inline void publish(uint32_t addr, uint32_t bytes, uint32_t second = 0) {
        ++tag;
        noc_semaphore_wait_min(ptr(ready), tag * count);
        *ptr(ticket) = tag;
        noc_async_write_multicast(addr, range(addr), bytes, count, true);
        if (second) {
            noc_async_write_multicast(second, range(second), bytes, count, true);
        }
        noc_semaphore_set_multicast(ticket, range(done), count);
        noc_async_write_barrier();
    }
};
}  // namespace project
