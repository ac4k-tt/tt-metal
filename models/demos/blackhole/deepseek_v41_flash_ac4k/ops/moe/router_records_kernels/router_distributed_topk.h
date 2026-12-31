// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "../moe_verify_rows.h"
#include "router_score_exchange.h"
#include "router_topk.h"

namespace route_distributed {
// The bias reader uses CB8[3328:3456]; these three 96-byte slots follow it.
constexpr uint32_t record_offset = 3584, helper_done = 3;

inline void notify_column_rows(uint32_t col, uint32_t ready_id, uint32_t begin, uint32_t end) {
    constexpr uint32_t first = 28;
#ifdef MOE_WINDOW_ARG
#pragma GCC unroll 4
#endif
    for (uint32_t t = begin; t < end; ++t) {
        const uint32_t x = get_arg_val<uint32_t>(first + 2 * t);
        const uint32_t y = get_arg_val<uint32_t>(first + 2 * t + 1);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(ready_id)), 1u << col);
    }
    noc_async_atomic_barrier();
}

inline void publish_column(uint32_t col) {
    cb_wait_front(6, 1);
    cb_wait_front(7, 1);
    constexpr uint32_t ready_id = 1;
#ifdef MOE_WINDOW_ARG
    const uint32_t end = moe_verify::window().count;
#else
    constexpr uint32_t end = get_compile_time_arg_val(0);
#endif
    notify_column_rows(col, ready_id, 0, end);
}

struct BeginScan {
    void operator()() const {}
};

template <uint32_t first, uint32_t end, uint32_t ready_id, bool reset_ready = true, typename Prepare = BeginScan>
inline void scan_columns(
    uint32_t row, uint32_t stripe, uint32_t scratch, route_topk::Candidates& top, Prepare prepare = {}) {
    const auto* ranks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    auto* ready = route_scores::sem(ready_id);
    for (uint32_t col = stripe + first; col < end; col += 3) {
        const uint32_t bit = 1u << col;
        {
            while ((*ready & bit) == 0) {
                invalidate_l1_cache();
            }
        }
        {
            route_scores::gather(row, scratch, col, col + 1);
            prepare();
            top.scan_four<0, 32>(ranks + col * 32, col * 32);
        }
    }
    if constexpr (reset_ready) {
        *ready = 0;
    }
}

inline uint32_t scan_stripe(uint32_t row, uint32_t stripe, uint32_t scratch) {
    const uint32_t addr = scratch + record_offset + stripe * route_topk::stripe_stride_words * sizeof(uint32_t);
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    route_topk::Candidates top;
    scan_columns<0, 12, 1>(row, stripe, scratch, top);
    const auto* scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1536);
    for (uint32_t j = 0; j < 6; ++j) {
        record[j] = top.keys[j];
        record[6 + j] = top.ids[j];
        record[12 + j] = scores[top.ids[j]];
    }
    return addr;
}

inline void projection_helper(uint32_t bank, uint32_t group) {
    const uint32_t worker = group * 8 + bank;
    const uint32_t row = worker % 12;
#ifdef MOE_WINDOW_ARG
    if (row >= moe_verify::window().count) return;
#endif
    if (row >= get_compile_time_arg_val(0)) {
        return;
    }
    const uint32_t record = scan_stripe(row, worker / 12, get_write_ptr(8));
    // CB8 has the same base on both the helper and its row owner.
    constexpr uint32_t dst_arg = 4;
    const uint32_t x = get_arg_val<uint32_t>(dst_arg + 2 * row);
    const uint32_t y = get_arg_val<uint32_t>(dst_arg + 2 * row + 1);
    noc_async_write(record, get_noc_addr(x, y, record), route_topk::candidate_words * sizeof(uint32_t));
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(helper_done)), 1);
    noc_async_atomic_barrier();
}

inline void select_row(
    [[maybe_unused]] uint32_t row, uint32_t scratch, uint32_t (&ids)[6], [[maybe_unused]] uint32_t* scores = nullptr) {
    scan_stripe(row, 2, scratch);
    route_scores::wait_reset(helper_done, 2);
    const auto* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + record_offset);
    route_topk::merge_three_cached(records, ids, scores);
}
}  // namespace route_distributed
