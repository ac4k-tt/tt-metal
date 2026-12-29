// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "split_down.h"
#include "route_loop.h"

namespace splitk {
// The primary publishes its reserved CB3 destination before the upper reader
// writes it. This works for noncontiguous placements and on both buffer wraps.
constexpr uint32_t paired_destination_sem = 11;
constexpr uint32_t paired_ready_sem = 12;

// Native Down4 DRAM layout per bank is [5 output groups, 9 input panels, 4 tiles].
// A reader owns exactly 10 output tiles: two full groups and half the middle one.
template <bool Upper, typename Visit>
inline void paired_ranges(uint32_t stage, Visit visit) {
    const uint32_t first_panel = stage == 0 ? 0 : stage == 1 ? 2 : 6;
    const uint32_t panels = down_read_panels[stage];
    const uint32_t first_group = Upper ? 2 : 0;
    const uint32_t end_group = Upper ? 5 : 3;
    for (uint32_t g = first_group; g < end_group; ++g) {
        const uint32_t start = (g * columns + first_panel) * 4;
        if (g == 2) {
            for (uint32_t j = 0; j < panels; ++j) {
                visit((start + j * 4 + (Upper ? 2 : 0)) * bfp4_bytes, 2 * bfp4_bytes, g);
            }
        } else {
            // The non-stream path covers 36 tiles per group. Bound each packet
            // to 18 tiles, the transfer size used by the one-reader schedule.
            for (uint32_t t = 0; t < 4 * panels; t += 18) {
                const uint32_t left = 4 * panels - t;
                visit((start + t) * bfp4_bytes, (left < 18 ? left : 18) * bfp4_bytes, g);
            }
        }
    }
}


template <bool Upper>
inline void read_paired_down(const ExpertBlock& block, PreviousWeightPages& previous) {
    constexpr bool split_down_tail = true;
    const uint32_t bank = get_arg_val<uint32_t>(6);
    const uint32_t weight_base = get_arg_val<uint32_t>(2);
    const uint8_t weight_noc = noc_index;
    auto dram = get_noc_addr_from_bank_id<true>(bank, weight_base, weight_noc);
    constexpr uint32_t total_tiles = output_tiles * columns;
#ifdef L1_EPOCH_DOWN_CREDIT
    auto* credit=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(24))+10*block.sequence;
    noc_semaphore_wait_min(credit,groups);
    noc_semaphore_set(credit,0);
#else
    auto* a_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(down_sem));
    noc_semaphore_wait_min(a_ready, (block.sequence + 1) * groups);
#endif
    cb_reserve_back(cb_down_weights, total_tiles);
    const uint32_t local = get_write_ptr(cb_down_weights);
    // DRAM always holds both 90-page halves for each expert.
    const uint32_t expert_offset = block.id * output_tiles * columns * bfp4_bytes;
#ifdef H8_REUSE_WEIGHT_PAGES
    const bool repeated = previous.expert == block.id;
    const bool in_place = repeated && local == previous.address;
    const auto source = repeated ? get_noc_addr(previous.address, weight_noc) : dram;
    const uint32_t reader_offset = repeated ? 0 : expert_offset;
    previous = {block.id, local};
#else
    constexpr bool in_place = false;
    const auto source = dram;
    const uint32_t reader_offset = expert_offset;
#endif
    constexpr uint32_t stages = down_prefixes;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, weight_noc);
    for (uint32_t stage = in_place ? stages : 0; stage < stages; ++stage) {
        const uint32_t id = stage + 1;
        const uint8_t issue_port = weight_noc;
        noc_async_read_set_trid(id, issue_port);
        paired_ranges<Upper>(stage, [&](uint32_t offset, uint32_t bytes, uint32_t) {
            noc_async_read_one_packet_set_state<true>(source, bytes, bank % 4, issue_port);
            noc_async_read_one_packet_with_state_with_trid(source, reader_offset + offset, local + offset, id, issue_port);
        });
    }
    noc_async_read_set_trid(0, weight_noc);
    for (uint32_t stage = 0; stage < stages; ++stage) {
        noc_async_read_barrier_with_trid(stage + 1, weight_noc);
        // Use 10 credits per K panel for owner-packed CB3 and 20 for native Down4.
        cb_push_back(cb_down_weights, down_read_panels[stage] * (total_tiles / columns));
    }
}
}  // namespace splitk
