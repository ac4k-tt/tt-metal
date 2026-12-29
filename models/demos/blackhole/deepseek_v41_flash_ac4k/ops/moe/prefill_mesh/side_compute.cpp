// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/clamped_silu_glu.h"
#include "api/dataflow/circular_buffer.h"
#ifdef PACK_X
#include "mesh_pack.hpp"
#endif

void kernel_main() {
    static_assert(DST_ACCUM_MODE);
    constexpr uint32_t m = get_compile_time_arg_val(0), x = 4, w = 5, y = 6;
    compute_kernel_hw_startup<SrcOrder::Reverse>(x, w, y);
#ifdef PACK_X
    pack_expert_input();
    reconfig_data_format(w, x);
    pack_reconfig_data_format(12, y);
#endif
    clamped_silu_glu_tile_init();
    cb_reserve_back(y, m);
    // Adjacent DST columns are the Gate and Up of one channel tile.
    // Three token tiles fit at once, and two remain on the long lane.
    for (uint32_t offset = 0; offset < m; offset += 3) {
        const uint32_t rows = m - offset < 3 ? m - offset : 3;
        matmul_block_init(x, w, 0, 2, rows, 8);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 160; k += 8) {
            cb_wait_front(x, rows * 8);
            cb_wait_front(w, 16);
            matmul_block_k(x, w, 0, 0, 0, 0, 2, rows, 8, 8, 2);
            cb_pop_front(x, rows * 8);
            cb_pop_front(w, 16);
        }
        for (uint32_t r = 0; r < rows; ++r) {
            clamped_silu_glu_tile(2 * r, 2 * r + 1, 2 * r);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < rows; ++r) {
            pack_tile<true>(2 * r, y, offset + r);
        }
        tile_regs_release();
    }
    cb_push_back(y, m);
#ifdef PACK_X
    if constexpr (m == 5) {
        // With the full-sync FP32 destination, all eight BF8_B tiles fit.
        // The writer releases the complete table after the last relay.
        constexpr uint32_t input = 0, output = 16;
        reconfig_data_format(input, input);
        pack_reconfig_data_format(y, output);
        pack_untilize_init<8, 8>(input, output);
        for (uint32_t i = 0; i < 32; ++i) {
            cb_wait_front(input, 9);
            cb_reserve_back(output, 32);
            pack_untilize_block<8, 8>(input, 1, output, 0);
            cb_pop_front(input, 9);
            cb_push_back(output, 32);
        }
        pack_untilize_uninit(output);
    }
#endif
}
