// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "splitk_link.h"


#include "route_loop.h"

static void run_block(const splitk::ExpertBlock& block) {
    using namespace splitk;
    const uint32_t down = get_arg_val<uint32_t>(2);
    const uint32_t expert = block.id;
    const uint32_t bank = get_arg_val<uint32_t>(6);
    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(down_sem));
    noc_semaphore_wait_min(count, (block.sequence + 1) * groups);
    constexpr uint32_t column_group = 4;
    constexpr uint32_t panels_per_read[] = {2, 4, 3};
    cb_reserve_back(cb_down_weights, columns * output_tiles);
    const uint32_t dest = get_write_ptr(cb_down_weights);
    const auto base = get_noc_addr_from_bank_id<true>(bank, down);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t first_panel = 0;
    for (uint32_t part = 0; part < 3; ++part) {
        const uint32_t bytes = panels_per_read[part] * column_group * bfp4_bytes;
        noc_async_read_set_trid(part + 1);
        noc_async_read_one_packet_set_state<true>(base, bytes, bank % 4);
        for (uint32_t group = 0; group < output_tiles / column_group; ++group) {
            const uint32_t offset = (group * columns + first_panel) * column_group * bfp4_bytes;
            const uint32_t src = expert * columns * output_tiles * bfp4_bytes + offset;
            noc_async_read_one_packet_with_state_with_trid(base, src, dest + offset, part + 1);
        }
        first_panel += panels_per_read[part];
    }
    // Drain the issue buffer before polling the last transaction ID.
    noc_async_read_set_trid(0);
    // Every prefix has all five column groups. The physical L1 layout remains Down4.
    for (uint32_t part = 0; part < 3; ++part) {
        noc_async_read_barrier_with_trid(part + 1);
        cb_push_back(cb_down_weights, panels_per_read[part] * output_tiles);
    }
}


#include "paired_down_reader.h"

void kernel_main() {
    splitk::PreviousWeightPages previous;
    if (get_absolute_logical_y() == PAIRED_DOWN_READERS) {
        splitk::for_each_block([&](const splitk::ExpertBlock& b) { splitk::read_paired_down<true>(b, previous); });
    } else {
        splitk::for_each_block([&](const splitk::ExpertBlock& b) { splitk::read_paired_down<false>(b, previous); });
    }
}
