// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "../moe_verify_rows.h"
#include "router_r_geometry.h"

namespace route_input {
constexpr uint32_t k_tiles = 20;
constexpr uint32_t shard_bytes = 640 * sizeof(uint16_t);

inline uint32_t logical_k_slice(uint32_t physical_bank) { return physical_bank; }

inline void share_with_projection_rows(uint32_t raw, uint32_t bytes) {
    for (uint32_t peer = 0; peer < route_projection::rows - 1; ++peer) {
        const uint32_t x = get_arg_val<uint32_t>(28 + 2 * peer);
        const uint32_t y = get_arg_val<uint32_t>(29 + 2 * peer);
        noc_async_write(raw, get_noc_addr(x, y, raw), bytes);
    }
}

inline void publish_leader_input(uint32_t bank) { cb_push_back(0, k_tiles); }

inline void read_and_share(uint32_t bank, uint32_t hidden) {
#ifdef MOE_WINDOW_ARG
    // All three projection workers load disjoint bands and forward them to their two peers.
    static_assert(route_projection::rows == 3);
    const uint32_t live = moe_verify::window().count;
    const uint32_t first = get_arg_val<uint32_t>(1) * 4;
    const uint32_t tokens = live < first + 4 ? live : first + 4;
#else
    constexpr uint32_t first = 0, tokens = get_compile_time_arg_val(0);
#endif
    cb_reserve_back(0, k_tiles);
    const uint32_t raw = get_write_ptr(0);

    const uint32_t slice_offset = logical_k_slice(bank) * shard_bytes;
    for (uint32_t t = first; t < tokens; ++t) {
#ifdef MOE_WINDOW_ARG
        const uint32_t page = moe_verify::window().row[t];
#else
        const uint32_t page = t;
#endif
        const auto src = get_noc_addr_from_bank_id<true>(page % 8, hidden + (page / 8) * 10240 + slice_offset);
        noc_async_read(src, raw + t * shard_bytes, shard_bytes);
    }
    noc_async_read_barrier();
    if (tokens > first) {
        share_with_projection_rows(raw + first * shard_bytes, (tokens - first) * shard_bytes);
    }
    noc_async_write_barrier();
    for (uint32_t peer = 0; peer < route_projection::rows - 1; ++peer) {
        const uint32_t x = get_arg_val<uint32_t>(28 + 2 * peer);
        const uint32_t y = get_arg_val<uint32_t>(29 + 2 * peer);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
    }
    noc_async_atomic_barrier();
#ifdef MOE_WINDOW_ARG
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready, route_projection::rows - 1);
    *ready = 0;
#endif
    publish_leader_input(bank);
}

inline void receive() {
    cb_reserve_back(0, k_tiles);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready, 1);
    *ready = 0;
    cb_push_back(0, k_tiles);
}
}  // namespace route_input
