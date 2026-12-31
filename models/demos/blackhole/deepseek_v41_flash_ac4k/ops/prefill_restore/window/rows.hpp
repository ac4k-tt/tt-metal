// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace handoff {
constexpr uint32_t layers = 40, ports = 8, ring = 192, window = 128;
constexpr uint32_t row_bytes = 1024, rows = 8, bytes = rows * row_bytes, max_packets = 17;
constexpr uint32_t stripe = 160;
using Word = volatile tt_l1_ptr uint32_t*;
inline Word word(uint32_t a) { return reinterpret_cast<Word>(a); }
inline void wait(uint32_t a, uint32_t n = 1) { noc_semaphore_wait_min(word(a), n); }

inline uint32_t page(uint32_t j) { return get_write_ptr(1) + j * bytes; }
inline uint32_t arrived(uint32_t j) { return get_write_ptr(0) + j * 64; }
inline uint32_t ready(uint32_t layer, uint32_t j) { return get_write_ptr(0) + (j * layers + layer) * 16; }
inline uint64_t addr(uint32_t core, uint32_t a) {
    const uint32_t xy = get_common_arg_val<uint32_t>(core);
    return get_noc_addr(xy & 255, xy >> 8, a);
}
inline uint64_t remote(uint32_t core, uint32_t a) {
    const uint32_t xy = get_common_arg_val<uint32_t>(core);
    return get_noc_addr(xy & 255, xy >> 8, a, 0);
}
inline uint32_t children(uint32_t rank, uint32_t root, uint32_t layer) {
    const uint32_t dy = ((rank >> 2) - (root >> 2)) & 7;
    const uint32_t dx = (rank - root) & 3;
    const uint32_t packed = get_common_arg_val<uint32_t>(ports + layers + dy * 4 + dx);
    return (packed >> (((layer >> 1) & 3) * 8)) & 15;
}
}  // namespace handoff
