// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace restore {
constexpr uint32_t senders = 4, workers = 100;
constexpr uint32_t rows = 16, bytes = rows * 512, depth = 16;
constexpr uint32_t width = 20, batch = workers / width;
constexpr uint32_t xy_count = senders + workers;
using Words = volatile tt_l1_ptr uint32_t*;
inline Words word(uint32_t p) { return reinterpret_cast<Words>(p); }
inline void wait(uint32_t p, uint32_t n = 1) { noc_semaphore_wait_min(word(p), n); }
inline uint64_t dest(uint32_t slot, uint32_t p) {
    const uint32_t xy = get_common_arg_val<uint32_t>(slot);
    return get_noc_addr(xy & 255, xy >> 8, p);
}
inline uint64_t remote(uint32_t slot, uint32_t p) {
    const uint32_t xy = get_common_arg_val<uint32_t>(slot);
    return get_noc_addr(xy & 255, xy >> 8, p, 0);
}
inline uint32_t payload(uint32_t t) { return get_write_ptr(1) + (t % depth) * bytes; }
inline uint32_t received(uint32_t t) { return get_write_ptr(0) + (t % depth) * 64; }
inline uint32_t ready(uint32_t w) { return get_write_ptr(0) + 1024 + 4 * w; }
inline uint32_t read_done(uint32_t t) { return get_write_ptr(0) + 1536 + (t % depth) * 64; }
inline uint32_t steps(uint32_t pages) { return (pages + batch - 1) / batch; }
inline uint32_t active(uint32_t pages, uint32_t t) {
    const uint32_t left = pages - t * batch;
    return (left < batch ? left : batch) * width;
}

// A physical column has two adjacent replicas in the source TP8 group.
// Each sends to three consecutive rows away from its sibling.
struct Path {
    uint32_t delta, direction, hop;
    Path(uint32_t rank, uint32_t group) :
        delta((rank / 4 + 8 - 2 * group) & 7),
        direction(delta == 0 || delta >= 5 ? 0 : 1),
        hop(direction ? delta - 1 : ((8 - delta) & 7)) {}
    uint32_t lane(uint32_t w) const { return direction * 2 + w % 2; }
};
}  // namespace restore
