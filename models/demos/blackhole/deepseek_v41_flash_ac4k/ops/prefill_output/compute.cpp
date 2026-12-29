// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    static_assert(DST_ACCUM_MODE);
    constexpr uint32_t m = get_compile_time_arg_val(0) == 160 ? 4 : 1;
    constexpr uint32_t a = 8, b = 9, y = 5, k = 32;
    compute_kernel_hw_startup<SrcOrder::Reverse>(a, b, y);
    matmul_block_init(a, b, 0, 2, m, k);
    cb_reserve_back(y, 2 * m);
    tile_regs_acquire();
    for (uint32_t group = 0; group < 8; ++group) {
        cb_wait_front(a, m * k);
        cb_wait_front(b, 2 * k);
        for (uint32_t t = 0; t < k; t += 8) {
            matmul_block_k(a, b, t, 2 * t, 0, 0, 2, m, k, 8, 2);
        }
        cb_pop_front(a, m * k);
        cb_pop_front(b, k * 2);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 2 * m; ++i) {
        pack_tile(i, y);
    }
    tile_regs_release();
    cb_push_back(y, 2 * m);
}
