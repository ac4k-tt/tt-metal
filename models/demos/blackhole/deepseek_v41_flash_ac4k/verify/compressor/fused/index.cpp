// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack_untilize.h"

void kernel_main() {
    constexpr uint32_t activation = CP_U <= 2 ? 6 : 1;
    compute_kernel_hw_startup<SrcOrder::Reverse>(activation, 3, 2);
    cb_wait_front(18, 1);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(18, 0)))
        return;
    matmul_init(activation, 3);
#if CP_U == 4
    pack_untilize_dest_init<1>(2);
#endif
    cb_wait_front(3, 16);
    cb_reserve_back(2, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 16; i += 4) {
        cb_wait_front(activation, i + 4);
        for (uint32_t k = i; k < i + 4; ++k) matmul_tiles(activation, 3, k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
#if CP_U == 4
    pack_untilize_dest<1, 1, false, false, 32, 0>(2);
#else
    pack_tile(0, 2);
#endif
    tile_regs_release();
    cb_push_back(2, 1);
}
