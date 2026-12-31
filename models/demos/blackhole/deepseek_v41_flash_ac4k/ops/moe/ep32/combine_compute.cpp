// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t ranks = get_compile_time_arg_val(2);
    constexpr uint32_t width = ranks ? ranks : 6;
    static_assert(DST_ACCUM_MODE);
    compute_kernel_hw_startup(0, 0, 16);
    copy_init(0);
    binop_with_scalar_tile_init();
    add_binary_tile_init();
    for (uint32_t i = get_arg_val<uint32_t>(0); i < rows * 5; i += cores) {
        uint32_t n = ranks;
        if constexpr (!ranks) {
            cb_wait_front(1, 1);
            n = read_tile_value(1, 0, 0);
        }
        cb_reserve_back(16, 1);
        cb_wait_front(0, width);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        if constexpr (!ranks) {
            if (n) {
                mul_unary_tile(0, read_tile_value(1, 0, 7));
            }
        }
        for (uint32_t j = 1; j < n; j++) {
            copy_tile(0, j, 1);
            if constexpr (!ranks) {
                mul_unary_tile(1, read_tile_value(1, 0, 7 + j));
            }
            add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
        cb_pop_front(0, width);
        if constexpr (!ranks) {
            cb_pop_front(1, 1);
        }
    }
}
