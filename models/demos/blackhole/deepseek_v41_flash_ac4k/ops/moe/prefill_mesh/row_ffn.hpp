// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace ffn_row {
constexpr uint32_t length = get_compile_time_arg_val(0);
constexpr uint32_t jobs = get_compile_time_arg_val(1);
constexpr uint32_t groups = get_compile_time_arg_val(2);
constexpr uint32_t width = 9, helpers = 3, columns = 20;
#ifdef REUSE
constexpr uint32_t slots = 2;
#else
constexpr uint32_t slots = helpers;
#endif
constexpr uint32_t k_block = 16, blocks = 10;
// Distribute the ten K blocks round-robin. When the next window is
// prefetched, carry the producer sequence across the window boundary.
// Otherwise block 9 and the next block 0 would request the same producer
// before all nine consumers had returned the earlier credit.
inline uint32_t first_block(uint32_t job, uint32_t lane) {
    static_assert(slots <= helpers && blocks % helpers == 1);
    return (lane + helpers - job % helpers) % helpers;
}
inline uint32_t source_of(uint32_t job, uint32_t b) { return (job * blocks + b) % helpers; }
inline uint32_t ready_tag(uint32_t job, uint32_t b) { return (job * blocks + b) / helpers + 1; }
constexpr uint32_t fp4 = 576, fp8 = 1088;
constexpr uint32_t input_tiles = length * k_block;
constexpr uint32_t max_rows = length * 32;
constexpr uint32_t x_cb = 0, gate_cb = 1, up_cb = 2, down_cb = 3, act_cb = 6;
constexpr uint32_t out_cb = 9, mid_cb = 12, info_cb = 15;
constexpr uint32_t rm_cb = 16, tilized_cb = 20;
using Words = volatile tt_l1_ptr uint32_t*;
inline Words words(uint32_t a) { return reinterpret_cast<Words>(a); }
struct Job {
    uint32_t count;
    uint32_t offset;
    uint32_t local_id;
    inline uint32_t tiles() const { return (count + 31) / 32; }
};

inline Job task(Words list, uint32_t i) {
    const uint32_t p = 16 + i * 3;
    return {list[p], list[p + 1], list[p + 2]};
}
inline void wait(uint32_t address, uint32_t target) { noc_semaphore_wait_min(words(address), target); }

}  // namespace ffn_row
