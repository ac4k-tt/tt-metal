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
#include "slots.h"

inline void fast_post_compute() {
    constexpr uint32_t iters = get_compile_time_arg_val(AF_S_CT + 0), eps = get_compile_time_arg_val(AF_S_CT + 1);
    constexpr uint32_t ss_eps = get_compile_time_arg_val(AF_S_CT + 2);
    constexpr auto reuse = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    compute_kernel_hw_startup(2, 1, 5);
    DeviceZoneScopedN("QC_ALL");
    cb_wait_front(0, 5);
    cb_wait_front(2, 1);
    for (uint32_t group = 0; group < AF_POST_GROUPS; ++group) {
        if constexpr (AF_POST_GROUPS > 1) {
            reconfig_data_format(2, 1);
        }
        cb_wait_front(1, 4);

        // Identical projection order to mhc_post2. Column 24 contains the
        // sum of squares of the four distinct Attention input streams.
        matmul_init(2, 1);
        tile_regs_acquire();
        for (uint32_t p = 0; p < 4; ++p) {
            matmul_tiles(2, 1, 0, p, 0);
        }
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
        binop_with_scalar_tile_init();
        add_unary_tile(0, ss_eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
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
        if constexpr (AF_POST_GROUPS > 1) {
            cb_pop_front(1, 4);
            cb_pop_front(3, 1);
        }
    }
}
