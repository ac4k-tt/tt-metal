// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace route_back {
constexpr uint32_t workers = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);
#ifdef PANEL_EXCHANGE
constexpr uint32_t ports = 8, part = 15, choices = 1, tile = 576, halves = 1;
constexpr uint32_t reducers = workers, slots = rows;
#else
constexpr uint32_t ports = 8, part = 5, choices = 6, tile = 4096, halves = 2;
constexpr uint32_t reducers = 64;
constexpr uint32_t slots = (rows + reducers - 1) / reducers;
#endif
constexpr uint32_t ring = 4, source = 6, scales = 7, values = 16, final_out = 17;
constexpr uint32_t writable = 5, armed_load = 6, returned = 7, local_ready = 8;
constexpr uint32_t bundle = 4, packet = part * tile / halves;
constexpr uint32_t inbox = 0, lengths = 1, staging = 2, orders = 3, scratch = 4, headers = 5;
constexpr uint32_t armed = 0, start = 1, peers = 2, release = 3, received = 4;
static_assert((rows < reducers || rows % reducers == 0) && slots <= 8);
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t addr) { return reinterpret_cast<Words>(addr); }
inline uint64_t address(uint32_t id, uint32_t dst) {
    const uint32_t xy = get_common_arg_val<uint32_t>(id);
    return get_noc_addr(xy & 255, xy >> 8, dst);
}
inline uint64_t lane(uint32_t w, uint32_t dst) { return address(ports + w, dst); }
inline void wait(uint32_t addr, uint32_t count = 1) { noc_semaphore_wait_min(ptr(addr), count); }
inline void signal(uint32_t port, uint32_t id) { noc_semaphore_inc(address(port, get_semaphore(id)), 1); }
inline uint32_t ready(uint32_t w) { return get_write_ptr(scratch) + rows * 64 + 4 * w; }
inline uint32_t position(uint32_t rank) {
    // Same contributor order as the two-axis TTNN return (ordering
    // across columns, then the eight rows within each column).
    return (rank % 4) * 8 + rank / 4;
}
inline uint32_t mask(Words record) {
    uint32_t senders = 0;
    for (uint32_t j = 0; j < choices; ++j) {
        const uint32_t id = record[j] & 0xffff;
        if (id < 384) {
            senders |= 1u << position(id / 12);
        }
    }
    return senders;
}
inline uint32_t pop(uint32_t v) {
    v -= (v >> 1) & 0x55555555u;
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return (((v + (v >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
}
}  // namespace route_back
