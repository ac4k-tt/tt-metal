// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t width = m == 1 ? 4 : 1, passes = m == 1 ? 1 : 20;
    constexpr uint32_t x = 11, w = 12, y = 13;
    compute_kernel_hw_startup<SrcOrder::Reverse>(x, w, y);
    matmul_block_init(x, w, 0, width, m, 72);
    cb_wait_front(x, m * 72);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        cb_reserve_back(y, m * width);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 72; k += 8) {
            cb_wait_front(w, width * 8);
            matmul_block_k(x, w, k, 0, 0, 0, width, m, 72, 8, width);
            cb_pop_front(w, width * 8);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < m * width; ++i) {
            pack_tile(i, y);
        }
        tile_regs_release();
        cb_push_back(y, m * width);
    }
    cb_pop_front(x, m * 72);
}
