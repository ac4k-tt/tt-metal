// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace keys {
constexpr uint32_t ports = 8, workers = 100, max_rounds = 5;
constexpr uint32_t tile = 1088, planes = 4, bytes = planes * tile;
constexpr uint32_t fanin = 8, xy = ports + workers, tables = xy + 32;
constexpr uint32_t users = get_compile_time_arg_val(0);
using Words = volatile tt_l1_ptr uint32_t*;
inline Words word(uint32_t p) { return reinterpret_cast<Words>(p); }
inline uint32_t received(uint32_t n) { return get_write_ptr(0) + 64 * n; }
inline uint32_t ready(uint32_t w, uint32_t index) { return get_write_ptr(0) + 4 * (w + index * workers); }
inline uint32_t payload(uint32_t n) { return get_write_ptr(1) + bytes * n; }
inline void wait(uint32_t flag, uint32_t n = 1) { noc_semaphore_wait_min(word(flag), n); }
inline uint64_t dest(uint32_t i, uint32_t p) {
    const uint32_t v = get_common_arg_val<uint32_t>(i);
    return get_noc_addr(v & 255, v >> 8, p);
}
inline uint64_t remote(uint32_t i, uint32_t p) {
    const uint32_t v = get_common_arg_val<uint32_t>(i);
    return get_noc_addr(v & 255, v >> 8, p, 0);
}
struct Plan {
    uint32_t id, w, user, rank, first, length, mask;
    Plan() :
        id(get_arg_val<uint32_t>(0)),
        w(get_arg_val<uint32_t>(1)),
        user(get_arg_val<uint32_t>(2)),
        rank((id + 32 - 8 * (user / users)) & 31),
        first(get_arg_val<uint32_t>(3)),
        length(get_arg_val<uint32_t>(4) * 5),
        mask(get_common_arg_val<uint32_t>(xy + rank)) {}
    uint32_t children(uint32_t src) const { return (mask >> (src * 4)) & 15; }
    bool send(uint32_t src) const { return children(src) & (1u << (w / 2)); }
    uint32_t active(uint32_t i) const { return (length - i) > workers ? workers : (length - i); }
};
}  // namespace keys
