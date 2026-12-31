// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

#define ROUTER_SCORE_VECTOR_MODE VectorMode::R

#include "router_score_vector.h"

#include "../moe_verify_rows.h"

void kernel_main() {
    constexpr uint32_t partial = 4, bias = 5, score = 6, rank = 7;
    compute_kernel_hw_startup(partial, bias, score);
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif
    constexpr uint32_t first_count = 8;
    cb_wait_front(partial, first_count);
    cb_reserve_back(score, 1);
    cb_reserve_back(rank, 1);
    tile_regs_acquire();
    copy_init(partial);
    copy_block(partial, 0, 0, 8);
    // Softplus and sqrt share the three programmable SFPU constants.
    // Keep the FP32 intermediate in DST until both faces have consumed softplus.
    softplus_tile_init();
#if defined(MOE_WINDOW_ARG) && defined(TRISC_MATH)
    const auto live = moe_verify::window().count;
    if (live <= 4) {
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, router_softplus_four, 0, ROUTER_SCORE_VECTOR_MODE);
    } else if (live <= 8) {
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, router_softplus_eight, 0, ROUTER_SCORE_VECTOR_MODE);
    } else
#endif
    {
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, router_softplus_all, 0, ROUTER_SCORE_VECTOR_MODE));
    }
    sqrt_tile_init();
#if defined(MOE_WINDOW_ARG) && defined(TRISC_MATH)
    if (live <= 4) {
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, router_score_four, 0, ROUTER_SCORE_VECTOR_MODE);
    } else if (live <= 8) {
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, router_score_eight, 0, ROUTER_SCORE_VECTOR_MODE);
    } else
#endif
    {
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, router_score_and_rank, 0, ROUTER_SCORE_VECTOR_MODE));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, score);
    pack_tile(2, rank);
    tile_regs_release();
    cb_push_back(score, 1);
    cb_push_back(rank, 1);
    cb_pop_front(partial, first_count);
}
