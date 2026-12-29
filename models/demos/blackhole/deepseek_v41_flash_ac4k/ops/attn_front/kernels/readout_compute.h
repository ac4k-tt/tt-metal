// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Adapted from mhc_cn_compute. h_g = bf16(sum_t A_t @ X_(t,g)); partial = sum_g h_g^2 @ ones; (exchange in
// the reader); rs = rsqrt(TOT + eps'); out_g = bf16(h_g * rs * w_g).

#include <cstdint>
#include "chunk.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

#include "slots.h"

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
inline void average() {
#pragma GCC unroll 4
    for (int i = 0; i < 32; ++i) {
        const sfpi::vFloat a = sfpi::dst_reg[i], b = sfpi::dst_reg[i + 32];
        const sfpi::vFloat c = sfpi::dst_reg[i + 64], d = sfpi::dst_reg[i + 96];
        sfpi::dst_reg[i] = (((a + b) + c) + d) * 0.25f;
    }
}
}  // namespace ckernel::sfpu
#endif

inline void project() {
    constexpr uint32_t x = 20, w = 11, select = 15, sq = 14, out = 17;
    reconfig_data_format(x, x);
    pack_reconfig_data_format(out);
    mul_init(x, x);
    cb_reserve_back(sq, 20);
    for (uint32_t i = 0; i < 20; i += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_tiles(x, x, i + j, i + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, sq);
        }
        tile_regs_release();
        cb_push_back(sq, 4);
    }

    reconfig_data_format(x, w);
    matmul_init(x, w);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 20; b += 5) {
        cb_wait_front(w, b + 5);
        for (uint32_t i = b; i < b + 5; ++i) {
            matmul_tiles(x, w, i, i, 0);
        }
    }
    // The four streams of X are already arranged as rows of 32 columns.
    // Use the spare 25th column for the matching sum of squares.
    cb_wait_front(select, 1);
    cb_wait_front(sq, 20);
    for (uint32_t i = 0; i < 20; ++i) {
        matmul_tiles(sq, select, i, 0, 0);
    }
    tile_regs_commit();
    cb_reserve_back(out, 1);
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
}

// Setup only uses CB descriptors. In the early schedule it can run
// while the preceding pack or the RMS fanout is still in flight. All
// data accesses, pops and DST acquisitions remain after the wait.
template <uint32_t stage, typename Init, typename Wait>
inline void prepare_readout(Init init, Wait wait) {
    static_assert(stage < 5);
    if constexpr (AF_EARLY_INIT) {
        init();
    } else {
        wait();
    }
    if constexpr (AF_EARLY_INIT) {
        wait();
    } else {
        init();
    }
}

inline void readout_compute() {
    constexpr uint32_t T = get_compile_time_arg_val(AF_C_CT + 0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(AF_C_CT + 1);
    constexpr bool tap = get_compile_time_arg_val(AF_C_CT + 2);
    constexpr uint32_t cb_a = 0, cb_x = 20, cb_ones = 2, cb_hs = 23, cb_sq = 4, cb_p = 5;
    constexpr uint32_t cb_w = 7, cb_rs = 8, cb_out = 10, cb_slot = 13;
    constexpr uint32_t ng = 5, G = 4;
    constexpr uint32_t first_y = 4, initial_wait = ng;
    compute_kernel_hw_startup(cb_a, cb_x, cb_hs);
    CircularBuffer a(cb_a), x(cb_x), ones(cb_ones), hs(cb_hs), sq(cb_sq), p(cb_p), w(cb_w), rs(cb_rs), out(cb_out);
    prepare_readout<0>(
        [&]() {
            reconfig_data_format(cb_a, cb_x);
            matmul_init(cb_a, cb_x);
        },
        [&]() {
            a.wait_front(G);
            x.wait_front(ng * G);
        });
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t g = pass ? first_y : 0;
        const uint32_t n = norm_batch(pass, first_y);
        hs.reserve_back(n);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t q = 0; q < G; ++q) {
                matmul_tiles(cb_a, cb_x, q, q * ng + g + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, cb_hs);
        }
        tile_regs_release();
        hs.push_back(n);
    }

    prepare_readout<1>(
        [&]() {
            pack_reconfig_data_format(cb_sq);
            reconfig_data_format(cb_hs, cb_hs);
            mul_init(cb_hs, cb_hs);
        },
        [&]() { hs.wait_front(initial_wait); });
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t g = pass ? first_y : 0;
        const uint32_t n = norm_batch(pass, first_y);
        sq.reserve_back(n);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            mul_tiles(cb_hs, cb_hs, g + j, g + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, cb_sq);
        }
        tile_regs_release();
        sq.push_back(n);
    }
    prepare_readout<2>(
        [&]() {
            reconfig_data_format(cb_sq, cb_ones);
            matmul_init(cb_sq, cb_ones);
        },
        [&]() {
            ones.wait_front(1);
            sq.wait_front(initial_wait);
        });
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

    // slots[k,t] is the FP32 partial sum from core k for row t.
    CircularBuffer slots(cb_slot);
    constexpr uint32_t cb_tot = 6;
    CircularBuffer tot(cb_tot);
    prepare_readout<3>([&]() { transpose_init(cb_slot); }, [&]() { slots.wait_front(1); });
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
    prepare_readout<4>(
        [&]() {
            reconfig_data_format(cb_tot, cb_ones);
            matmul_init(cb_tot, cb_ones);
        },
        [&]() { tot.wait_front(1); });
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

    // Keep the normalized FP32 value in DST through the row broadcast.
    // Do not commute the Blackhole operands: the scale must be on the right.
    constexpr auto reuse = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    pack_reconfig_data_format(cb_out);
    static_assert(AF_H_BATCH > 0 && AF_H_BATCH < ng && ng == 5);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t g = pass == 0 ? 0 : AF_H_BATCH;
        const uint32_t n = norm_batch(pass, AF_H_BATCH);
        out.reserve_back(n);
        tile_regs_acquire();
        reconfig_data_format(cb_hs, cb_rs);
        mul_init(cb_hs, cb_rs);
        for (uint32_t j = 0; j < n; ++j) {
            mul_tiles(cb_hs, cb_rs, g + j, 0, j);
        }
        reconfig_data_format(cb_w, cb_w);
        state_configure(cb_w, __LINE__);
        UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, reuse>(false, false, cb_w)));
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, MATH_FIDELITY, reuse>(
            cb_w, cb_w, false)));
        for (uint32_t j = 0; j < n; ++j) {
            UNPACK((llk_unpack_A<BroadcastType::ROW, true, reuse>(cb_w, g + j)));
            MATH((llk_math_eltwise_binary<
                  EltwiseBinaryType::ELWMUL,
                  BroadcastType::ROW,
                  DST_ACCUM_MODE,
                  MATH_FIDELITY,
                  reuse>(cb_w, cb_w, j, true)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        out.push_back(n);
    }

    project();
    if (tap) {
        // CB21 is an FP32 unpack-to-DST alias of X. Never compute a tap
        // from BF16 Y, or from X after an Attention writeback.
        constexpr uint32_t fp = 21;
        reconfig_data_format(fp, fp);
        copy_init(fp);
        pack_reconfig_data_format(19);
        cb_reserve_back(19, ng);
        for (uint32_t g = 0; g < ng; ++g) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(fp, j * ng + g, j);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::average, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 19);
            tile_regs_release();
            cb_push_back(19, 1);
        }
    }
}
