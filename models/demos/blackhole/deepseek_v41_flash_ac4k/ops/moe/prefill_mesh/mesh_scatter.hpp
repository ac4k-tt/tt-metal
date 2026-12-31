// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "valid_rows.hpp"

namespace scatter32 {

constexpr uint32_t own = get_compile_time_arg_val(0);
constexpr uint32_t rows = (own / 32) * 20;
constexpr uint32_t workers = rows;
constexpr uint32_t packet = 9 * 1088;
constexpr uint32_t slots = rows / workers;
constexpr uint32_t entries = slots * 32;
constexpr uint32_t ports = 8, planners = 12, experts = 96;
constexpr uint32_t route_bytes = 12;
constexpr uint32_t flags = entries * packet, scores = flags + entries * 64;
// The packet already carries ids and scores in its ninth tile.
constexpr uint32_t hist = scores;
constexpr uint32_t cursors = hist + experts * 4;
constexpr uint32_t space = cursors + experts * 4;
static_assert(own == 160 || own == 32);
static_assert(space <= 34 * packet);

using Words = volatile tt_l1_ptr uint32_t*;
inline Words words(uint32_t p) { return reinterpret_cast<Words>(p); }
inline void wait(uint32_t p, uint32_t n = 1) { noc_semaphore_wait_min(words(p), n); }
inline uint32_t base() { return get_read_ptr(0); }
inline uint32_t local(uint32_t i) { return base() + packet * i; }
inline uint32_t arrival(uint32_t i) { return base() + flags + i * 64; }
inline uint32_t ready(uint32_t p, uint32_t source) { return base() + (p * 32 + source) * 4; }
inline uint64_t addr(uint32_t id, uint32_t p) {
    const uint32_t xy = get_common_arg_val<uint32_t>(id);
    return get_noc_addr(xy & 255, xy >> 8, p, 0);
}
inline uint64_t worker(uint32_t w, uint32_t p) { return addr(ports + planners + w, p); }
inline uint64_t planner(uint32_t i, uint32_t p) { return addr(ports + i, p); }
inline uint32_t origin(uint32_t rank, uint32_t disp) {
    return (((rank >> 2) - (disp >> 2)) & 7) * 4 + ((rank - disp) & 3);
}

#ifdef PREFILL_LENGTH_WORD
// A packet represents one 32-row strip in an owner's contiguous shard.
// All copies on the spanning tree use the same absolute origin.
inline bool live_packet(uint32_t valid, uint32_t from, uint32_t p) {
    const uint32_t rank = get_common_arg_val<uint32_t>(ports + planners + workers + 1);
    return origin(rank, from) * own + p / 20 * 32 < valid;
}
inline uint32_t live_rows(uint32_t scratch) {
    return prefill_rows(get_common_arg_val<uint32_t>(ports + planners + workers), scratch);
}
#endif
}  // namespace scatter32
