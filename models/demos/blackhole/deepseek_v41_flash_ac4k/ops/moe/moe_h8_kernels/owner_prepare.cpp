// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "make_plan.h"
#ifdef H8_SHARE_ROWS
#include "prove_rows.h"
#endif

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif

    using namespace splitk;
    constexpr uint32_t rows = 48;
    constexpr uint32_t stride = ((routed_slots * 2 + L1_ALIGNMENT - 1) / L1_ALIGNMENT) * L1_ALIGNMENT / 2;
    constexpr uint32_t shard_bytes = 1280;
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
    build_plan<rows, stride, true>(plan, records, first_expert);

    if (worker_row == 8 && bank == 0) {
        // The public return kernel reads the 195-word route header followed by the original (row,slot) hits.
        auto* source = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(&plan->active_count);
        auto* dest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(5));
        for (uint32_t i = 0; i < route_words + plan->hit_count; ++i) dest[i] = source[i];
    }
#ifdef H8_SHARE_ROWS
    // Even a perfect equality proof cannot eliminate more than (raw H8 batches - active experts).
    // On Blackhole, removing five or fewer cold batches did not repay the exact 10 KiB proof.
    uint32_t batches = 0;
    for (uint32_t a = 0; a < plan->active_count && batches < plan->active_count + 6; ++a) {
        const uint32_t e = plan->active_ids[a];
        batches += (plan->offsets[e+1] - plan->offsets[e] + 7) / 8;
    }
    auto* scatter = slot_scatter(plan);
    if (batches >= plan->active_count + 6) {
        uint64_t live = 0;
        auto* hits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(plan + 1);
        for (uint32_t i = 0; i < plan->hit_count; ++i) live |= uint64_t(1) << source_row(hits[i]);
        const uint32_t classes = prove_rows(x, live, scratch);
        auto* aliases = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(classes);
        auto* working = reinterpret_cast<tt_l1_ptr ShareScratch*>(classes + aliases_bytes);
        share_rows(plan, aliases, *working);
    } else {
        scatter->enabled = 0;
        if (get_arg_val<uint32_t>(10) == owner_rows) {
            auto* aliases = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(11));
            for (uint32_t r = 0; r < owner_rows; ++r) aliases[r*8] = r;
        }
    }
#endif
    if (worker_row == 0) {
        // Each of the eight A workers owns 640 columns of all live X rows.
        const uint32_t hidden = get_arg_val<uint32_t>(4);
        auto* hits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(plan + 1);
        uint64_t selected = 0;
        for (uint32_t i = 0; i < plan->hit_count; ++i) selected |= uint64_t(1) << source_row(hits[i]);
        for (uint32_t row = 0; row < rows; ++row) {
            if ((selected >> row) & 1) {
                noc_async_read(x.get_noc_addr(row, bank * shard_bytes), hidden + row * shard_bytes, shard_bytes);
            }
        }
        noc_async_read_barrier();
        for (uint32_t lane = 1; lane < 3; ++lane) {
#ifdef H8_SHARE_ROWS
            const uint32_t arg = helper_coordinates + 2*(lane*8 + bank);
#else
            const uint32_t arg = 10 + 2*(lane-1);
#endif
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg+1), get_semaphore(2)), 1);
        }
        noc_async_atomic_barrier();
    }
    // The two other A rows read the first A row's X shard. Its NoC reads must have completed.
    if (worker_row == 1 || worker_row == 2) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    }
    cb_push_back(15, 1);
}
