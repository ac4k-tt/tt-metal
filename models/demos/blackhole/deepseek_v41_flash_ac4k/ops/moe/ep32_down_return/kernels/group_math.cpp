// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t src = 5, scales = 6, out = 16;
    static_assert(DST_ACCUM_MODE);
    compute_kernel_hw_startup(src, src, out);
    copy_init(src);
    binop_with_scalar_tile_init();
    add_binary_tile_init();
    while (true) {
        cb_wait_front(scales, 1);
        const uint32_t k = read_tile_value(scales, 0, 0);
        if (!k) {
            cb_pop_front(scales, 1);
            break;
        }
        cb_wait_front(src, 30);
        cb_reserve_back(out, 5);
        tile_regs_acquire();
        for (uint32_t i = 0; i < k; i++) {
            const uint32_t scale = read_tile_value(scales, 0, 1 + i);
            for (uint32_t c = 0; c < 5; c++) {
                const uint32_t col = i ? 5 : c;
                copy_tile(src, i * 5 + c, col);
                mul_unary_tile(col, scale);
                if (i) {
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(c, 5, c);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 5; c++) {
            pack_tile(c, out);
        }
        tile_regs_release();
        cb_push_back(out, 5);
        cb_pop_front(src, 30);
        cb_pop_front(scales, 1);
    }
}
