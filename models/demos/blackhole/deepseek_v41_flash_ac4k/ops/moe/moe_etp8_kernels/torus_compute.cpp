// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "api/compute/eltwise_binary.h"

#include "../moe_verify_rows.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 3, 6);
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif
#ifdef TRISC_UNPACK
    cb_wait_front(10, 1);
    invalidate_l1_cache();
    auto* counters = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_l1_byte_address(get_operand_id(10), 0));
#endif
    for (uint32_t stage = 0; stage < 3; ++stage) {
        const uint32_t tiles = get_arg_val<uint32_t>(stage);
        const uint32_t lhs = stage, rhs = stage + 3, dst = stage + 6;
#ifdef TRISC_UNPACK
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters[stage]);
#endif
        constexpr uint32_t chunk = get_compile_time_arg_val(0);
        // Put the partial packet first. The stripe uses the same bytes and packet count,
        // and its leading pages can enter the next reduction round earlier.
        const uint32_t first_packet = 1 + (tiles - 1) % chunk;
        for (uint32_t packet = 0, offset = 0; offset < tiles; ++packet) {
            const uint32_t pages = packet == 0 ? first_packet : chunk;
            cb_wait_front(lhs, pages);
#ifdef TRISC_UNPACK
            // Each stage has its own inbox. Fabric increments the counter after
            // placing the packet, so UNPACK can consume it during other NoC work.
            do {
                invalidate_l1_cache();
            } while (*ready < packet + 1);
#endif
            cb_reserve_back(dst, pages);
            add_init(lhs, rhs, false);
            for (uint32_t base = 0; base < pages; base += 4) {
                const uint32_t batch = std::min<uint32_t>(4, pages - base);
                tile_regs_acquire();
                for (uint32_t i = 0; i < batch; ++i) {
                    add_tiles(lhs, rhs, base + i, offset + base + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < batch; ++i) {
                    pack_tile(i, dst);
                }
                tile_regs_release();
            }
            cb_push_back(dst, pages);
            cb_pop_front(lhs, pages);
            offset += pages;
        }
    }
}
