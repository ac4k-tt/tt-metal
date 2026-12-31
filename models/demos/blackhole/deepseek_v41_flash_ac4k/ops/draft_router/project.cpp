// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t w = get_compile_time_arg_val(0), out = get_compile_time_arg_val(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(10, w, out);
    matmul_init(10, w);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 160; k += 8) {
        cb_wait_front(10, k + 8);
        cb_wait_front(w, k + 8);
#pragma GCC unroll 8
        for (uint32_t j = k; j < k + 8; ++j) {
            matmul_tiles(10, w, j, j, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
}
