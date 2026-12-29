// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 19, 20);
    matmul_block_init(2, 19, 0, 4, 1, 1);
    cb_wait_front(19, 36);
    cb_reserve_back(20, 4);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 9; ++k) {
        cb_wait_front(2, k + 1);
        matmul_block(2, 19, k, k * 4, 0, false, 4, 1, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile(i, 20);
    }
    tile_regs_release();
    cb_push_back(20, 4);
}
