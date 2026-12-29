// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    matmul_init(0, 1);
    cb_wait_front(0, 2);
    cb_wait_front(1, 2);
    cb_reserve_back(2, 2);
    tile_regs_acquire();
    matmul_tiles(0, 1, 0, 0, 0);
    matmul_tiles(0, 1, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 2);
    pack_tile(1, 2);
    tile_regs_release();
    cb_push_back(2, 2);
}
