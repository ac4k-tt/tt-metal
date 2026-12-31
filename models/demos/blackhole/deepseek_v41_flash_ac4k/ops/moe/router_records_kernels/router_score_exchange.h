// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace route_scores {
// Semaphores 0/1 carry the original partial and row readiness barriers, and
// 2 is Dispatch readiness. In stream mode each three-column wave gets a
// distinct counter. Local RISC handoff uses 6/7 independently of the waves.
constexpr uint32_t wave_sem(uint32_t wave) { return wave == 0 ? 1 : wave + 2; }
constexpr uint32_t assist_start = 6, assist_done = 7;

inline volatile tt_l1_ptr uint32_t* sem(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

inline void wait_reset(uint32_t id, uint32_t expected) {
    auto* counter = sem(id);
    noc_semaphore_wait(counter, expected);
    *counter = 0;
}

inline void publish(uint32_t id) {
    cb_wait_front(6, 1);
    cb_wait_front(7, 1);
    for (uint32_t t = 0; t < get_compile_time_arg_val(0); ++t) {
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * t);
        const uint32_t y = get_arg_val<uint32_t>(5 + 2 * t);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(id)), 1);
    }
    noc_async_atomic_barrier();
}

inline void gather(uint32_t row, uint32_t scratch, uint32_t first, uint32_t end) {
    // Every reducer allocates CBs 6/7 at the same L1 addresses. Producers
    // keep both source tiles live through completion of all row owners.
    const uint32_t rank = get_read_ptr(7) + row * 64;
    const uint32_t score = get_read_ptr(6) + row * 64;
    for (uint32_t n = first; n < end; ++n) {
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * n);
        const uint32_t y = get_arg_val<uint32_t>(5 + 2 * n);
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t src_x = x, src_y = y, face_offset = f * 1024;
            const uint32_t off = n * 128 + f * 64;
            const uint32_t source_offset = face_offset;
            noc_async_read(get_noc_addr(src_x, src_y, rank + source_offset), scratch + off, 64);
            noc_async_read(get_noc_addr(src_x, src_y, score + source_offset), scratch + 1536 + off, 64);
        }
    }
    noc_async_read_barrier();
}

template <uint32_t wave>
inline void gather_wave(uint32_t row, uint32_t scratch) {
    wait_reset(wave_sem(wave), 3);
    gather(row, scratch, wave * 3, wave * 3 + 3);
}
}  // namespace route_scores
