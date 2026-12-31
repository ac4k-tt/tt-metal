// SPDX-License-Identifier: Apache-2.0
#include "splitk_link.h"
#include "route_loop.h"
inline uint32_t panel_for_wave(uint32_t slot,bool){ return slot; }

// One A row owns every 'groups'-th output panel. All eight banks participate in each panel.
static void run_block(const splitk::ExpertBlock& block, splitk::PreviousWeightPages& previous) {
    using namespace splitk;
    const uint8_t route_noc = noc_index;
    constexpr uint32_t waves = columns / groups;
    constexpr uint32_t projections = 2 * waves;
    constexpr uint32_t projection_bytes = k_tiles * bfp4_bytes;
    constexpr uint32_t signal_wave = prefetch_remaining >= waves ? 0 : waves - prefetch_remaining;
    const uint32_t bank = get_arg_val<uint32_t>(6);
    const uint32_t lane = get_arg_val<uint32_t>(7);
#ifdef L1_EPOCH_DOWN_CREDIT
    const uint32_t credit=get_arg_val<uint32_t>(24)+block.sequence*10*sizeof(uint32_t);
#else
    const uint32_t credit=get_semaphore(down_sem);
#endif
    const auto down_signal = get_noc_addr(bx(bank), by(bank), credit, route_noc);
    constexpr uint32_t helper = 27 + 2 * columns;
    const auto upper_signal = get_noc_addr(get_arg_val<uint32_t>(helper), get_arg_val<uint32_t>(helper + 1), credit, route_noc);
    const auto dram = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(1), route_noc);

    // For long runs of distinct experts, keep one weight VC per bank and
    // finish its Gate/Up burst before admitting Down traffic. Small plans
    // retain the original lookahead to keep the final Down panels busy.
#ifdef H8_SUSTAINED
    const auto* plan = reinterpret_cast<const volatile tt_l1_ptr RoutePlan*>(
        get_arg_val<uint32_t>(get_compile_time_arg_val(14)));
    const bool sustained = plan->active_count >= 16;
#else
    constexpr bool sustained = false;
#endif
    const uint32_t release_after = sustained ? projections : 2 * signal_wave;
    if (release_after == 0) {
        noc_semaphore_inc(down_signal, 1, route_noc);
        noc_semaphore_inc(upper_signal, 1, route_noc);
    }
#ifdef H8_EARLY_GU
    const uint32_t issued = (block.sequence == 0 && plan->active_count >= H8_EARLY_GU) ? projections : 0;
#else
    constexpr uint32_t issued = 0;
#endif
    if (issued==0) {
        cb_reserve_back(cb_pair_weights, projections * k_tiles);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, route_noc);
    }
    const auto dest = get_write_ptr(cb_pair_weights);
#ifdef H8_REUSE_WEIGHT_PAGES
    const bool repeated = previous.expert == block.id;
    const bool in_place = repeated && previous.address == dest;
    const auto weight_base = repeated ? get_noc_addr(previous.address, route_noc) : dram;
    previous = {block.id, dest};
#else
    constexpr bool repeated = false, in_place = false;
    const auto weight_base = dram;
#endif
    const uint32_t weight_vc = sustained ? bank % 4 : (bank + lane) % 4;
    if (issued == 0) noc_async_read_one_packet_set_state<true>(weight_base, projection_bytes, weight_vc, route_noc);
    const uint32_t begin=issued;
    for (uint32_t i = in_place ? projections : begin; i < projections; ++i) {
        const uint32_t j=panel_for_wave((i/2)*groups+lane,!block.has_next);
        const uint32_t off = repeated ? i * projection_bytes : ((block.id * columns + j) * 2 + i % 2) * projection_bytes;
        noc_async_read_set_trid(i + 1, route_noc);
        noc_async_read_one_packet_with_state_with_trid(weight_base, off, dest + i * projection_bytes, i + 1, route_noc);
    }

    // Single-window X has a 640-column shard per bank. A paired owner
    // holds two complete rows per worker and fetches its own bank slice.
    // This L1-to-L1 gather has a separate NoC transaction ID from all weight reads.
    constexpr uint32_t row_bytes = k_tiles * 32 * sizeof(uint16_t);
    constexpr uint32_t x_trid = 15;
    cb_reserve_back(7, 32);
    const uint32_t x_scratch = get_write_ptr(7);
#ifdef PAIRED_X_ROWS
    noc_async_read_set_trid(x_trid, route_noc);
    for (uint32_t r = 0; r < block.rows; ++r) {
        const uint32_t row = source_row(block.hits[r]);
        const uint32_t xy = get_common_arg_val<uint32_t>(row / 2);
        const uint32_t off = ((row & 1) * banks + bank) * row_bytes;
        const auto src = get_noc_addr(xy & 65535, xy >> 16, get_arg_val<uint32_t>(0) + off, route_noc);
        noc_async_read_one_packet_set_state<true>(src, row_bytes, (bank + lane) % 4, route_noc);
        noc_async_read_one_packet_with_state_with_trid(src, 0, x_scratch + r * row_bytes, x_trid, route_noc);
    }
#else
    const auto x_base = get_noc_addr(get_arg_val<uint32_t>(25), get_arg_val<uint32_t>(26),
                                      get_arg_val<uint32_t>(0), route_noc);
    noc_async_read_set_trid(x_trid, route_noc);
    noc_async_read_one_packet_set_state<true>(x_base, row_bytes, (bank + lane) % 4, route_noc);
    for (uint32_t r = 0; r < block.rows; ++r) {
        noc_async_read_one_packet_with_state_with_trid(
            x_base, source_row(block.hits[r]) * row_bytes, x_scratch + r * row_bytes, x_trid, route_noc);
    }
#endif
    // Selecting the next ID waits for the read command buffer. Only then may
    // zero outstanding on x_trid mean that the final X read has completed.
    noc_async_read_set_trid(0, route_noc);
    noc_async_read_barrier_with_trid(x_trid, route_noc);
    cb_push_back(7, 32);

    for (uint32_t i = 0; i < projections; ++i) {
        noc_async_read_barrier_with_trid(i + 1, route_noc);
        cb_push_back(cb_pair_weights, k_tiles);
        if (i + 1 == release_after) {
            noc_semaphore_inc(down_signal, 1, route_noc);
            noc_semaphore_inc(upper_signal, 1, route_noc);
        }
    }
}

#ifdef H8_EARLY_GU
static inline void issue_first() {
    using namespace splitk;
    constexpr uint32_t projections = 2 * columns / groups, bytes = k_tiles * bfp4_bytes;
    static_assert(projections == 6);
    auto* ticket = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    noc_semaphore_wait_min(ticket, 1);
    const uint32_t id = *ticket - 1;
    if (id >= local_experts) return;
    const uint32_t bank = get_arg_val<uint32_t>(6), lane = get_arg_val<uint32_t>(7);
    const auto dram = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(1), noc_index);
    cb_reserve_back(cb_pair_weights, projections * k_tiles);
    const uint32_t dest = get_write_ptr(cb_pair_weights);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(dram, bytes, bank % 4, noc_index);
#pragma GCC unroll 6
    for (uint32_t i = 0; i < projections; ++i) {
        const uint32_t panel = (i / 2) * groups + lane;
        const uint32_t off = ((id * columns + panel) * 2 + i % 2) * bytes;
        noc_async_read_set_trid(i + 1, noc_index);
        noc_async_read_one_packet_with_state_with_trid(dram, off, dest + i * bytes, i + 1, noc_index);
    }
    // run_block retains all TRID checks and Down credit timing. CB1's
    // write pointer does not advance until that block pushes its pages.
    noc_async_read_set_trid(0, noc_index);
}
#endif

void kernel_main() {
#ifdef H8_EARLY_GU
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif
    issue_first();
#endif
    splitk::PreviousWeightPages previous;
    splitk::for_each_block([&](const splitk::ExpertBlock& block) { run_block(block, previous); });
    // Drain the final Down-reader credits before the worker is reused.
    noc_async_atomic_barrier();
}
