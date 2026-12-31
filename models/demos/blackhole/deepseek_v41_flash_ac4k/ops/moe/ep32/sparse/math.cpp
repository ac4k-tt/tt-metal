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
    constexpr uint32_t rows = get_compile_time_arg_val(1), slots = (rows + 63) / 64;
    static_assert(DST_ACCUM_MODE);
    const uint32_t w = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(6, 6, 16);
    copy_init(6);
    binop_with_scalar_tile_init();
    add_binary_tile_init();
    cb_wait_front(1, 1);
    const uint32_t total = read_tile_value(1, 0, 1);
    for (uint32_t j = 0; j < total; ++j) {
        cb_wait_front(7, 1);
        const uint32_t hits = read_tile_value(7, 0, 0);
        cb_wait_front(6, 30);
        cb_reserve_back(16, 5);
        tile_regs_acquire();
        for (uint32_t i = 0; i < hits; ++i) {
            const uint32_t weight = read_tile_value(7, 0, i + 1);
            for (uint32_t col = 0; col < 5; ++col) {
                uint32_t dest = i == 0 ? col : 5;
                copy_tile(6, i * 5 + col, dest);
                mul_unary_tile(dest, weight);
                if (i != 0) {
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(col, 5, col);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 5; c++) {
            pack_tile(c, 16);
        }
        tile_regs_release();
        cb_push_back(16, 5);
        cb_pop_front(6, 30);
        cb_pop_front(7, 1);
    }
    if (w < 64 && w < rows) {
        reconfig_data_format_srca(0);
        copy_init(0);
        pack_reconfig_data_format(17);
        cb_wait_front(0, slots * 30);
        for (uint32_t j = 0; j < slots; j++) {
            const uint32_t count = read_tile_value(1, 0, j + 2);
            cb_reserve_back(17, 5);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 5; c++) {
                copy_tile(0, j * 30 + c, c);
            }
            for (uint32_t i = 1; i < count; ++i) {
                for (uint32_t c = 0; c < 5; c++) {
                    copy_tile(0, j * 30 + i * 5 + c, 5);
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(c, 5, c);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 5; c++) {
                pack_tile(c, 17);
            }
            tile_regs_release();
            cb_push_back(17, 5);
        }
        cb_pop_front(0, slots * 30);
    }
}
