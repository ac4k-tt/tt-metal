// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 0, 1);
    const uint32_t rank = get_arg_val<uint32_t>(0);
    // Match two_rows Linear. For owner 7, the last operation adds source 7
    // to the accumulator of sources 0..6, just as for owner 6.
    const uint32_t split = rank < 7 ? rank : 6;
    cb_wait_front(0, 16);
    cb_reserve_back(1, 4);
    tile_regs_acquire();
    copy_init(0);
    for (uint32_t t = 0; t < 2; ++t) {
        copy_tile(0, t, t);
        copy_tile(0, 14 + t, 2 + t);
    }
    constexpr auto reuse = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    add_reuse_dest_init<reuse>(0);
    for (uint32_t i = 1; i <= 6; ++i) {
        const uint32_t source = i <= split ? i : 7 - (i - split);
        const uint32_t arm = i <= split ? 0 : 2;
        for (uint32_t t = 0; t < 2; ++t) {
            add_reuse_dest_tiles<reuse>(0, 2 * source + t, arm + t);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; ++t) {
        pack_tile(t, 1);
    }
    tile_regs_release();
    cb_push_back(1, 4);
    cb_pop_front(0, 16);

    cb_wait_front(1, 4);
    cb_reserve_back(2, 2);
    tile_regs_acquire();
    add_init(1, 1, false);
    for (uint32_t t = 0; t < 2; ++t) {
        add_tiles(1, 1, t, 2 + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 2; ++t) {
        pack_tile(t, 2);
    }
    tile_regs_release();
    cb_push_back(2, 2);
    cb_pop_front(1, 4);
}
