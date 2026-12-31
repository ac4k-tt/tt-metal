// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "route_plan.h"
#include "../moe_verify_rows.h"
namespace splitk {
struct ExpertBlock {
    uint32_t id, rows, sequence;
    const volatile uint32_t* hits;
    bool has_next;
};
// A reader owns the contents of its weight CB. A consumer only unpacks those pages.
// Initialize this record on every kernel invocation, including trace replay.
struct PreviousWeightPages {
    uint32_t expert = ~0u;
    uint32_t address = 0;
};
// A Down block can PACK directly to the B-local BF16 slot buffer when its
// live rows occupy consecutive [slot,token] pages. The short-row packer
// emits exactly one to sixteen rows. Other blocks use the existing scatter.
inline bool can_pack_down_to_slots(const ExpertBlock& block, uint32_t token_count) {
    if (block.rows == 0 || block.rows > 16) return false;
    if (block.rows == 1) return true;

    const uint32_t first = source_slot(block.hits[0]) * token_count + source_row(block.hits[0]);
    for (uint32_t row = 1; row < block.rows; ++row) {
        const uint32_t hit = block.hits[row];
        if (source_slot(hit) * token_count + source_row(hit) != first + row) return false;
    }
    return true;
}


template <typename Run>
inline void for_each_block(Run run) {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif
#ifdef H8_WAIT_OWNER
#ifdef COMPILE_FOR_TRISC
    // wait_front alone only blocks UNPACK. get_tile_address broadcasts
    // via the UNPACK mailbox so MATH and PACK cannot observe an old plan.
    CircularBuffer ready(15);
    ready.wait_front(1);
    (void)ready.get_tile_address(0);
#else
    cb_wait_front(15, 1);
#endif
    invalidate_l1_cache();
#endif
    // Compile-time arg 14 identifies the base RT slot following all placement coordinates.
    uint32_t addr = get_arg_val<uint32_t>(get_compile_time_arg_val(14));
    auto* hits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + sizeof(RoutePlan));
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(addr);
    uint32_t seq = 0;
    for (uint32_t i = 0; i < plan->active_count; ++i) {
        const uint32_t expert = plan->active_ids[i];
        const uint32_t end = plan->offsets[expert+1];
        for (uint32_t start = plan->offsets[expert]; start < end; start += 8) {
            const uint32_t left = end - start;
            run(ExpertBlock{expert, left < 8 ? left : 8, seq++, hits + start, (end - start > 8 || i + 1 < plan->active_count)});
        }
    }
}
}  // namespace splitk
