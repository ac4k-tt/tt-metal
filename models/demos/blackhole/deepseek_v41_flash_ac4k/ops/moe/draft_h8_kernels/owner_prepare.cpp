// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../moe_h8_kernels/make_plan.h"

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif

    using namespace splitk;
    constexpr uint32_t rows = DRAFT_ROWS * 4;
    constexpr uint32_t top_k = 3;
    constexpr uint32_t stride = ((routed_slots * 2 + L1_ALIGNMENT - 1) / L1_ALIGNMENT) * L1_ALIGNMENT / 2;
    const auto x = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 10240);
    const uint32_t ids = get_arg_val<uint32_t>(1), first_expert = get_arg_val<uint32_t>(2);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(get_arg_val<uint32_t>(3));
    const uint32_t bank = get_arg_val<uint32_t>(6), worker_row = get_arg_val<uint32_t>(7);
    const uint32_t drain_x = get_arg_val<uint32_t>(8), drain_y = get_arg_val<uint32_t>(9);

    cb_reserve_back(15, 1);
    const uint32_t scratch = get_write_ptr(15);
    noc_async_read(get_noc_addr(drain_x, drain_y, ids), scratch, rows * stride * sizeof(uint16_t));
    noc_async_read_barrier();
    auto* records = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
    build_plan<rows, stride, true, top_k>(plan, records, first_expert);

    if (worker_row == 8 && bank == 0) {
        // The public return kernel reads the 195-word route header followed by the original (row,slot) hits.
        auto* source = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(&plan->active_count);
        auto* dest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(5));
        for (uint32_t i = 0; i < route_words + plan->hit_count; ++i) dest[i] = source[i];
    }

    // Forty of Verify's 48 paired-owner shards hold the 80 incoming rows.
    // All three Gate/Up lanes can then read their bank slices from L1.
    constexpr uint32_t workers = rows / 2;
    const uint32_t worker = get_arg_val<uint32_t>(10);
    if (worker < workers) {
        const uint32_t hidden = get_arg_val<uint32_t>(4);
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t row = 2 * worker + i;
            bool live = false;
            for (uint32_t k = 0; k < top_k; ++k) {
                live |= uint32_t(records[row * stride + k]) - first_expert < local_experts;
            }
            if (live) {
                noc_async_read(x.get_noc_addr(row), hidden + i * 10240, 10240);
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 24; ++i) {
            const uint32_t xy = get_common_arg_val<uint32_t>((worker + i) % 24);
            noc_semaphore_inc(get_noc_addr(xy & 65535, xy >> 16, get_semaphore(2)), 1);
        }
        noc_async_atomic_barrier();
    }
    if (worker < 24) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), workers);
    }
    cb_push_back(15, 1);
}
