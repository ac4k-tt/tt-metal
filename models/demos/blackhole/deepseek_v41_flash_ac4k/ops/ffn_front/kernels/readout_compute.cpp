// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Adapted from mhc_cn_compute. h_g = bf16(sum_t A_t @ X_(t,g)); partial = sum_g h_g^2 @ ones; (exchange in
// the reader); rs = rsqrt(TOT + eps'); out_g = bf16(h_g * rs * w_g).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
// The product with the all-ones tile repeats each FP32 row sum in all
// 32 columns. One Blackhole SFPU vector covers four rows and eight even
// columns. Reuse it in both column parities of both horizontal faces.
template <uint32_t Rows>
inline void readout_inv_rms(uint32_t eps_bits) {
    static_assert(Rows == 12 || Rows == 24);
#pragma GCC unroll 6
    for (uint32_t q = 0; q < Rows / 4; ++q) {
        const uint32_t i = (q / 4) * 16 + (q % 4) * 2;
        const sfpi::vFloat sum = sfpi::dst_reg[i];
        const sfpi::vFloat inv = _calculate_sqrt_body_<APPROX, true, false>(sum + Converter::as_float(eps_bits));
        sfpi::dst_reg[i] = inv;
        sfpi::dst_reg[i + 1] = inv;
        sfpi::dst_reg[i + 8] = inv;
        sfpi::dst_reg[i + 9] = inv;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(2);
    constexpr uint32_t cb_hs = get_compile_time_arg_val(3);  // bf16 h
    constexpr uint32_t cb_sq = get_compile_time_arg_val(4);  // fp32 h^2
    constexpr uint32_t cb_p = get_compile_time_arg_val(5);   // fp32 partial
    constexpr uint32_t cb_tot = get_compile_time_arg_val(6);
    constexpr uint32_t cb_w = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rs = get_compile_time_arg_val(8);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(9);
    constexpr uint32_t cb_out = get_compile_time_arg_val(10);
    constexpr uint32_t T = get_compile_time_arg_val(11);
    constexpr uint32_t G = get_compile_time_arg_val(12);
    constexpr uint32_t GPC = get_compile_time_arg_val(13);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(14);
    constexpr uint32_t cb_slot = get_compile_time_arg_val(15);
    const uint32_t ng = GPC;

    compute_kernel_hw_startup(cb_a, cb_x, cb_hs);
    CircularBuffer a(cb_a), x(cb_x), ones(cb_ones), hs(cb_hs), sq(cb_sq), p(cb_p), tot(cb_tot), w(cb_w), rs(cb_rs),
        tmp(cb_tmp), out(cb_out);
    uint32_t active = G;
    if constexpr (get_compile_time_arg_val(16)) {
        cb_wait_front(18, 1);
        active = ckernel::read_tile_value(18, 0, 0);
    }
    a.wait_front(G);
    ones.wait_front(1);

    x.wait_front(ng * G);
    reconfig_data_format(cb_a, cb_x);
    matmul_init(cb_a, cb_x);
    for (uint32_t g = 0; g < ng; ++g) {
        tile_regs_acquire();
        for (uint32_t q = 0; q < active; ++q) {
            matmul_tiles(cb_a, cb_x, q, g * G + q, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        hs.reserve_back(1);
        pack_tile(0, cb_hs);
        hs.push_back(1);
        tile_regs_release();
    }
    x.pop_front(ng * G);

    hs.wait_front(ng);
    pack_reconfig_data_format(cb_sq);
    reconfig_data_format(cb_hs, cb_hs);
    mul_init(cb_hs, cb_hs);
    for (uint32_t g = 0; g < ng; ++g) {
        tile_regs_acquire();
        mul_tiles(cb_hs, cb_hs, g, g, 0);
        tile_regs_commit();
        tile_regs_wait();
        sq.reserve_back(1);
        pack_tile(0, cb_sq);
        sq.push_back(1);
        tile_regs_release();
    }

    sq.wait_front(ng);
    reconfig_data_format(cb_sq, cb_ones);
    matmul_init(cb_sq, cb_ones);
    tile_regs_acquire();
    for (uint32_t g = 0; g < ng; ++g) {
        matmul_tiles(cb_sq, cb_ones, g, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    p.reserve_back(1);
    pack_tile(0, cb_p);
    p.push_back(1);
    tile_regs_release();

    // Each sender owns one row in the received tile. Transpose once on
    // Tensix to recover R[t, k] with the original FP32 reduction order.
    CircularBuffer slots(cb_slot);
    slots.wait_front(1);
    transpose_init(cb_slot);
    tile_regs_acquire();
    transpose_tile(cb_slot, 0, 0);
    tile_regs_commit();
    slots.pop_front(1);
    tot.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, cb_tot);
    tile_regs_release();
    tot.push_back(1);

    // rs = rsqrt(R @ ones + eps')   (R[t, k] = partial sum of squares of core k, token t)
    tot.wait_front(1);
    reconfig_data_format(cb_tot, cb_ones);
    matmul_init(cb_tot, cb_ones);
    tile_regs_acquire();
    matmul_tiles(cb_tot, cb_ones, 0, 0, 0);
    rsqrt_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::readout_inv_rms<T>, 0, VectorMode::None, eps_bits)));
    tile_regs_commit();
    tile_regs_wait();
    rs.reserve_back(1);
    pack_tile(0, cb_rs);
    rs.push_back(1);
    tile_regs_release();
    rs.wait_front(1);
    w.wait_front(ng);

    reconfig_data_format(cb_hs, cb_rs);
    mul_init(cb_hs, cb_rs);
    for (uint32_t g = 0; g < ng; ++g) {
        tile_regs_acquire();
        mul_tiles(cb_hs, cb_rs, g, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        tmp.reserve_back(1);
        pack_tile(0, cb_tmp);
        tmp.push_back(1);
        tile_regs_release();
    }
    tmp.wait_front(ng);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format(cb_tmp, cb_w);
    mul_bcast_rows_init(cb_tmp, cb_w);
    for (uint32_t g = 0; g < ng; ++g) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_tmp, cb_w, g, g, 0);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(0, cb_out);
        out.push_back(1);
        tile_regs_release();
    }

    if constexpr (get_compile_time_arg_val(16)) {
        // Repack the rounded output, never recompute the gamma multiply.
        // Only the writer pops CB10, after the row-major copy is published.
        constexpr uint32_t cb_rm = 11;
        static_assert(GPC == 5);
        out.wait_front(5);
        // The last FP32 multiply has already been rounded to BF16 at
        // CB10. Move the five stored tiles as one row without arithmetic.
        reconfig_data_format(cb_out, cb_out);
        set_fp32_dest_acc<false>();
        pack_untilize_init<5, 5, false>(cb_out, cb_rm);
        CircularBuffer rm(cb_rm);
        rm.reserve_back(5);
        pack_untilize_block<5, 5, false>(cb_out, 1, cb_rm);
        rm.push_back(5);
        pack_untilize_uninit<false>(cb_rm);
        restore_fp32_dest_acc<false>();
    }
}
