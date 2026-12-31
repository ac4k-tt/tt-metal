// SPDX-License-Identifier: Apache-2.0
#define ALL_SINGLE_FACE 0
#include "splitk_link.h"
#include "split_down.h"
#include "route_loop.h"

static void run_block(const splitk::ExpertBlock& block) {
    using namespace splitk;
    const uint32_t panel = get_arg_val<uint32_t>(6);
    const uint32_t epoch = get_arg_val<uint32_t>(24) + block.sequence * 10 * sizeof(uint32_t);
    auto* bank_mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(epoch + panel * sizeof(uint32_t));
    cb_reserve_back(cb_inbox, 2);
    do { invalidate_l1_cache(); } while ((*bank_mask & 15u) != 15u);
    cb_push_back(cb_inbox, 2);
    cb_reserve_back(cb_inbox, panel_pages - 2);
    noc_semaphore_wait_min(bank_mask, (1u << banks) - 1);
    noc_semaphore_set(bank_mask, 0);
    cb_push_back(cb_inbox, panel_pages - 2);


    cb_wait_front(cb_reduced, 1);
    const uint32_t src = get_read_ptr(cb_reduced);
    constexpr uint32_t chunk = COLD_RING / 2;
    // cb_reduced publication follows consumption of this panel's eight A-bank partials.
    if ((block.sequence + 1) % chunk == 0 && block.sequence / chunk * chunk + COLD_RING < STREAM_EXPERTS) {
        const uint32_t slot = block.sequence / chunk;
        const uint32_t addr = get_arg_val<uint32_t>(24) + (slot * 10 + columns) * 4;
        for (uint32_t b = 0; b < banks; ++b) {
            const uint32_t sender = 25 + 2 * ((panel % groups) * banks + b);
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(sender), get_arg_val<uint32_t>(sender + 1), addr), 1);
        }
    }
    if (block.sequence >= COLD_RING && block.sequence % chunk == 0) {
        const uint32_t slot = (block.sequence - COLD_RING) / chunk;
        auto* ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(24) + (slot * 10 + columns) * 4);
        noc_semaphore_wait_min(ack, 2 * banks);
        noc_semaphore_set(ack, 0);
    }
    const uint32_t resident_seq = block.sequence % COLD_RING;
    const uint32_t dst = get_write_ptr(cb_activation) + (resident_seq * columns + panel) * bf16_bytes;
    for (uint32_t bank = 0; bank < banks; ++bank) {
        noc_async_write(src, get_noc_addr(bx(bank), by(bank), dst), 512 + block.rows * 32);
        noc_async_write(src, helper_address(bank, dst), 512 + block.rows * 32);
    }
    noc_async_write_barrier();
    for (uint32_t bank = 0; bank < banks; ++bank) {
        noc_semaphore_inc(get_noc_addr(bx(bank), by(bank), epoch + columns * sizeof(uint32_t)), 1u << panel);
        noc_semaphore_inc(helper_address(bank, epoch + columns * sizeof(uint32_t)), 1u << panel);
    }
    cb_pop_front(cb_reduced, 1);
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
    // Both A credits and activation-ready atomics use this writer's NoC.
    noc_async_atomic_barrier();
}
