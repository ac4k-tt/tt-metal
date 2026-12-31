// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "valid_rows.hpp"

namespace sum32 {
constexpr uint32_t workers = get_compile_time_arg_val(0), slots = get_compile_time_arg_val(1);
constexpr uint32_t ports = 8, tile = 4096, burst = 2, packet = tile * burst;
constexpr uint32_t rows = workers * slots / 40 * 32;
static_assert(workers * slots == 40 || workers * slots == 200);
constexpr uint32_t input = 0, remote = 1, staging = 2, scratch = 7, output = 16;
using Words = volatile tt_l1_ptr uint32_t*;
inline Words words(uint32_t address) { return reinterpret_cast<Words>(address); }
inline void wait(uint32_t address, uint32_t n = 1) { noc_semaphore_wait_min(words(address), n); }
inline uint32_t control() { return get_write_ptr(scratch); }

inline uint32_t ready(uint32_t w, uint32_t step) { return control() + 4 * (w * 32 + step); }
inline uint32_t arrived(uint32_t i) { return control() + i * 64; }
constexpr uint32_t window = RETURN_STEPS;
static_assert(window >= 4 && window <= 32);
constexpr uint32_t columns = rows / 32 * 5;
#ifdef DP_INBOX
static_assert(slots == 1 && workers == 40 && DP_INBOX + 3 < 64);
static_assert(DP_INBOX * 64 <= 4096);
constexpr uint32_t receive_packets = DP_INBOX;
inline uint32_t command(uint32_t k) {
    const uint32_t pair = get_arg_val<uint32_t>(5 + k / 2);
    return (pair >> (16 * (k & 1))) & 0xffff;
}
#else
constexpr uint32_t receive_packets = 31 * slots;
inline uint32_t command(uint32_t k) { return get_arg_val<uint32_t>(5 + k); }
#endif
inline uint32_t consumed(uint32_t step) { return control() + 4096 + step * 4; }
inline uint64_t address(uint32_t id, uint32_t p) {
    const uint32_t xy = get_common_arg_val<uint32_t>(id);
    return get_noc_addr(xy & 255, xy >> 8, p);
}
inline uint64_t worker(uint32_t w, uint32_t p) { return address(ports + w, p); }
#ifdef PREFILL_LENGTH_WORD
inline uint32_t live_rows(uint32_t offset) {
    return prefill_rows(get_common_arg_val<uint32_t>(ports + workers), control() + 17408 + offset);
}
#endif
}  // namespace sum32
