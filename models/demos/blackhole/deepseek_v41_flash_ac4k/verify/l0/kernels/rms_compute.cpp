// SPDX-License-Identifier: Apache-2.0
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "slice.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/dataflow/circular_buffer.h"

// Startup-only. Keep both FP32 matmul reductions in exactly the same order
// as the 32 N workers and the former root during online normalization.
void kernel_main() {
    constexpr uint32_t src = 20, x = 3, ones = 2, sq = 4, part = 5, partials = 6, rms = 21;
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(src, src, x);
    cb_wait_front(ones, 1);
    for (uint32_t g = get_arg_val<uint32_t>(0); g < get_arg_val<uint32_t>(1); ++g) {
        cb_wait_front(src, 160);
        reconfig_data_format(src, src);
        pack_reconfig_data_format(x);
        fast_tilize_init(src, 160, x);
        cb_reserve_back(x, 160);
        tilize_stripe<x>(0, 160);
        cb_push_back(x, 160);
        cb_pop_front(src, 160);
        fast_tilize_uninit(src, x, 160);
        cb_wait_front(x, 160);
        pack_reconfig_data_format(sq);
        for (uint32_t rank = 0; rank < 32; ++rank) {
            const uint32_t first = 5 * ((rank % 4) * 4 + rank / 8 + ((rank / 4) % 2) * 16);
            reconfig_data_format(x, x);
            mul_init(x, x);
            cb_reserve_back(sq, 5);
            for (uint32_t base = 0; base < 5; base += 4) {
                const uint32_t count = base == 0 ? 4 : 1;
                tile_regs_acquire();
                for (uint32_t i = 0; i < count; ++i) mul_tiles(x, x, first + base + i, first + base + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < count; ++i) pack_tile(i, sq);
                tile_regs_release();
            }
            cb_push_back(sq, 5);
            cb_wait_front(sq, 5);
            reconfig_data_format(sq, ones);
            matmul_init(sq, ones);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 5; ++i) matmul_tiles(sq, ones, i, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(part, 1);
            pack_tile(0, part);
            cb_push_back(part, 1);
            tile_regs_release();
            cb_pop_front(sq, 5);
        }
        cb_pop_front(x, 160);
        cb_wait_front(partials, 1);
        reconfig_data_format(partials, ones);
        matmul_init(partials, ones);
        tile_regs_acquire();
        matmul_tiles(partials, ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        // Only the first column is stored, spanning the two left faces.
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, ADD_UNARY, 8, DST_ACCUM_MODE),
            0,
            VectorMode::C,
            eps_bits));
        rsqrt_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), 0, VectorMode::C));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(rms, 1);
        pack_tile(0, rms);
        cb_push_back(rms, 1);
        tile_regs_release();
        cb_pop_front(partials, 1);
    }
}
