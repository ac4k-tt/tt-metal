// SPDX-License-Identifier: Apache-2.0
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "../../sinkhorn.h"
#include "api/compute/eltwise_unary/identity.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void restore_tail() {
    // Rows 0..7 contain the logical tokens. Move 16,18,20,22 from
    // lanes 4..7 of the odd vector to 0..3 of the even vector. The
    // sum of squares in column 24 (even lane 4) stays in place.
#pragma GCC unroll 2
    for (uint32_t f = 8; f <= 10; f += 2) {
        sfpi::vFloat fixed = sfpi::dst_reg[f + 1];
        const sfpi::vFloat even = sfpi::dst_reg[f];
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) fixed = sfpi::subvec_shflror1(fixed);
        v_if((sfpi::vConstTileId & 14) >= 8) { fixed = even; }
        v_endif;
        sfpi::dst_reg[f] = fixed;
    }
}

// Each sum is repeated across the tile width. Only rows 0,2,4,6
// enter the gates or the 4-by-4 matrix of this worker.
inline void projection_inv(uint32_t eps_bits) {
#pragma GCC unroll 2
    for (int i = 0; i < 4; i += 2) {
        sfpi::vFloat ss = sfpi::dst_reg[i];
        sfpi::vFloat inv = _calculate_sqrt_body_<APPROX, true, false>(ss + Converter::as_float(eps_bits));
        sfpi::dst_reg[i] = inv;
        sfpi::dst_reg[i + 1] = inv;
        sfpi::dst_reg[i + 8] = inv;
        sfpi::dst_reg[i + 9] = inv;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t iters = get_compile_time_arg_val(0), eps = get_compile_time_arg_val(1);
    constexpr uint32_t ss_eps = get_compile_time_arg_val(2);
    constexpr auto reuse = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    compute_kernel_hw_startup(2, 1, 5);
    DeviceZoneScopedN("QC_ALL");
    // restore_tail uses the SFPU before rsqrt_tile_init. Set up its
    // addressing here, independently of the preceding program.
    identity_tile_init();
    cb_wait_front(0, 5);
    cb_wait_front(2, 1);
    cb_wait_front(1, 5);

    // Identical projection order to mhc_post2. Column 24 contains the
    // sum of squares of the four distinct FFN input streams.
    matmul_init(2, 1);
    tile_regs_acquire();
    for (uint32_t p = 0; p < 5; ++p) {
        matmul_tiles(2, 1, 0, p, 0);
    }
#ifndef FFN_FULL_ROWS
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::restore_tail, 0, VectorMode::None)));
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(3, 1);
    pack_tile(0, 3);
    cb_push_back(3, 1);
    tile_regs_release();

    // Use the raw projection twice: broadcast ss with the last constant,
    // then scale the 24 columns. All subsequent steps stay in DST.
    cb_wait_front(3, 1);
    reconfig_data_format(3, 0);
    matmul_init(3, 0);
    tile_regs_acquire();
    matmul_tiles(3, 0, 0, 4, 0);
    rsqrt_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::projection_inv, 0, VectorMode::None, ss_eps)));
    mul_reuse_dest_init<reuse>(3);
    mul_reuse_dest_tiles<reuse>(3, 0, 0);
    // The former selector matmul put its diagonal scales in SrcA.
    // Swapping SrcA and SrcB changes Blackhole multiply precision.
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0);
    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0, 0, 0);
    add_reuse_dest_init<reuse>(0);
    add_reuse_dest_tiles<reuse>(0, 1, 0);
    transpose_dest_init<true>();
    transpose_dest<true>(0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::prepare_mix, 0, VectorMode::None)));
    sigmoid_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 4), 0, VectorMode::None));
    add_reuse_dest_init<reuse>(0);
    add_reuse_dest_tiles<reuse>(0, 2, 0);
    mul_reuse_dest_init<reuse>(0);
    mul_reuse_dest_tiles<reuse>(0, 3, 0);
    unary_min_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_max_min, (false, APPROX), 1, VectorMode::None, 0x42a00000u));
    exp_tile_init();
    exp_tile<false, false, InputClamping::ClampToNegative, 4>(1, VectorMode::None);
    recip_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::register_sinkhorn, 1, VectorMode::None, iters, eps)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::append_gates, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(5, 1);
    pack_tile(1, 5);
    cb_push_back(5, 1);
    tile_regs_release();
}
