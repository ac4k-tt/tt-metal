// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "router_topk.h"
#include "router_normalize.h"
#include "router_score_exchange.h"
#include "router_distributed_topk.h"

static inline float from_bits(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } value;
    value.u = bits;
    return value.f;
}

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    constexpr uint32_t tokens = get_compile_time_arg_val(0);
    constexpr uint32_t route_ready = get_compile_time_arg_val(1);
    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t dispatch_x = get_arg_val<uint32_t>(2);
    const uint32_t dispatch_y = get_arg_val<uint32_t>(3);
#ifdef MOE_WINDOW_ARG
    if (row >= moe_verify::window().count) return;
#endif
    if (row >= tokens) {
        return;
    }
    const uint32_t scratch = get_write_ptr(8);

    uint32_t packed_scores[6];
    route_topk::Candidates best;
    route_distributed::select_row(row, scratch, best.ids, packed_scores);
    float values[6];
    for (uint32_t j = 0; j < 6; ++j) {
        values[j] = from_bits(packed_scores[j]);
    }
    const float denom = route_normalize::score_denominator(values);
    const route_normalize::RowDenominator denominator(denom);
    constexpr uint32_t row_bytes = 32;
    const uint32_t local = scratch + 3072;
    // The two 12-worker NoC coordinate tables start at runtime argument 4.
    constexpr uint32_t output_arg = 4 + 2 * 12 * 2;
#ifdef ROUTER_PAIR_D1_X
#ifdef MOE_WINDOW_INDEX
    constexpr uint32_t first_row = MOE_WINDOW_INDEX * tokens;
#else
    constexpr uint32_t first_row = 0;
#endif
    const uint32_t destination = get_write_ptr(15) + (first_row + row) * row_bytes;
    const uint32_t ready_bit = get_arg_val<uint32_t>(output_arg);
#else
    const uint32_t destination = get_arg_val<uint32_t>(output_arg);
    const uint32_t ready_bit = get_arg_val<uint32_t>(output_arg + 1);
#endif
    auto* payload = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(local);
    for (uint32_t slot = 0; slot < 6; ++slot) {
        payload[slot] = static_cast<uint16_t>(best.ids[slot]);
        payload[8 + slot] = route_normalize::normalized_weight(values[slot], denominator);
    }
    payload[6] = payload[7] = payload[14] = payload[15] = 0;
    static_assert(row_bytes == 32);
    noc_async_write(local, get_noc_addr(dispatch_x, dispatch_y, destination), row_bytes);
#ifdef ROUTER_PAIR_D1_X
    if (row & 1) {
        noc_async_write(local, get_noc_addr(ROUTER_PAIR_D1_X, ROUTER_PAIR_D1_Y, destination), row_bytes);
    }
#endif
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(dispatch_x, dispatch_y, get_semaphore(route_ready)), ready_bit);
#ifdef ROUTER_PAIR_D1_X
    if (row & 1) {
        noc_semaphore_inc(get_noc_addr(ROUTER_PAIR_D1_X, ROUTER_PAIR_D1_Y, get_semaphore(route_ready)), ready_bit);
    }
#endif
    noc_async_atomic_barrier();
}
