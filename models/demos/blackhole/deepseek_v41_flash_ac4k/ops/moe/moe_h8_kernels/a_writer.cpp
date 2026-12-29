// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#define ALL_SINGLE_FACE 0
#include "splitk_link.h"
#include "splitk_bf16_rows.h"

#include "route_loop.h"
inline uint32_t panel_for_wave(uint32_t slot,bool){ return slot; }

static void run_block(const splitk::ExpertBlock& block) {
    using namespace splitk;
    const uint8_t route_noc = noc_index;
    const uint32_t rows = block.rows;
    const uint32_t bank = get_arg_val<uint32_t>(6);
    const uint32_t lane = get_arg_val<uint32_t>(7);
    // The three panel owners for this A row independently retire their chunk.
    // The route copy on A has no activation-mask consumer, so its per-epoch
    // mask word is available as a separate, zero-initialized cumulative counter.
    constexpr uint32_t chunk = COLD_RING / 2;
    if (block.sequence >= COLD_RING && block.sequence % chunk == 0) {
        const uint32_t epoch = (block.sequence - COLD_RING) / chunk;
        auto* ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(24) + (epoch * 10 + columns) * 4);
        noc_semaphore_wait_min(ack, columns / groups);
        noc_semaphore_set(ack, 0);
    }
    const uint32_t base = get_write_ptr(cb_inbox);
    for (uint32_t slot = lane; slot < columns; slot += groups) {
        const uint32_t j=panel_for_wave(slot,!block.has_next);
        const uint32_t target_x = get_arg_val<uint32_t>(27 + 2 * j);
        const uint32_t target_y = get_arg_val<uint32_t>(28 + 2 * j);
        const uint32_t ready = get_arg_val<uint32_t>(24) + (block.sequence * 10 + j) * sizeof(uint32_t);
        if (rows <= 8) {
            const uint32_t slot = cb_slot_for_panel(j, block.sequence);
            for (uint32_t projection = 0; projection < 2; ++projection) {
                cb_wait_front(cb_partial, projection + 1);
                const uint32_t src = get_read_ptr(cb_partial) + projection * fp32_bytes;
                const uint32_t pair = 2 * (bank / 4);
                const uint32_t bank_offset = ((bank % 4) / 2) * 2048 + (bank % 2) * 512;
                const uint32_t page = slot * panel_pages + pair + projection;
                const auto target = get_noc_addr(target_x, target_y, base + page * fp32_bytes + bank_offset, route_noc);
                noc_async_write(src, target, rows * 64, route_noc);
                noc_async_write(src + 1024, target + 1024, rows * 64, route_noc);
            }
            noc_async_write_barrier(route_noc);
            cb_pop_front(cb_partial, 2);
            noc_semaphore_inc(get_noc_addr(target_x, target_y, ready, route_noc), 1u << bank, route_noc);
            continue;
        }
        for (uint32_t projection = 0; projection < 2; ++projection) {
            cb_wait_front(cb_partial, 1);
            const uint32_t slot = cb_slot_for_panel(j, block.sequence);
            {
                const uint32_t dst = base + ((slot * banks + bank) * 2 + projection) * fp32_bytes;
                const auto target = get_noc_addr(target_x, target_y, dst, route_noc);
                const uint32_t src = get_read_ptr(cb_partial);
                bf16_row_segments(rows, [&](uint32_t offset, uint32_t bytes) {
                    noc_async_write(src + 2 * offset, target + 2 * offset, 2 * bytes, route_noc);
                });
            }
            noc_async_write_barrier(route_noc);
            cb_pop_front(cb_partial, 1);
        }
        noc_semaphore_inc(get_noc_addr(target_x, target_y, ready, route_noc), 1u << bank, route_noc);
    }
}

#ifdef H8_OWNER_COMMON
#include "fused_owner.h"
#endif

void kernel_main() {
#ifdef H8_OWNER_COMMON
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif
    splitk::prepare_owner();
#endif
    splitk::for_each_block(run_block);
    // A remote ready bit can already be visible while its NoC response
    // is still in flight. Retire all responses before the next kernel
    // snapshots NIU_MST_ATOMIC_RESP_RECEIVED on this worker.
    noc_async_atomic_barrier();
#if defined(H8_DRAM_RETURN) && !defined(H8_EXPERT_PROGRESS)
    if (get_absolute_logical_y() == 0 && get_absolute_logical_x() < 4) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(13)), 16);
    }
#endif
}
