// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "gate_partials.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_sigmoid.h"
#include "gate_reduce.h"
#include "gate_fold.h"
namespace ckernel::sfpu {
constexpr uint32_t stat_stride = ENGRAM_STAT_BANDS;
template <bool six = false>
inline void add_partial_impl() {
    using namespace sfpi;
#pragma GCC unroll 8
    for (uint32_t g = 0; g < get_compile_time_arg_val(0) / 4; ++g) {
#pragma GCC unroll 3
        for (uint32_t s = 0; s < 3; ++s) {
            const uint32_t i = s * stat_stride + g;
            vFloat a = dst_reg[i], b = dst_reg[i + 32];
            // Preserve the sequential FP32 lane order across each group of three.
            a = a + b;
            b = dst_reg[i + 64];
            a = a + b;
            b = dst_reg[i + 96];
            a = a + b;
            if constexpr (six) {
                a = a + dst_reg[i + 128];
                a = a + dst_reg[i + 160];
                a = a + dst_reg[i + 192];
            }
            dst_reg[i] = a;
        }
    }
}

inline void add_partial() { add_partial_impl<>(); }
// Each half tile holds the nine vectors for one 128-column lane. Load
// five tiles and consume their ten lanes without changing any FP32 sum.
template <bool first>
inline void add_pairs_impl() {
    using namespace sfpi;
#pragma GCC unroll 9
    for (uint32_t i = 0; i < 9; ++i) {
        vFloat a = dst_reg[i + 32];
        if constexpr (!first) {
            vFloat carry = dst_reg[i];
            a = carry + a;
        }
        a = a + dst_reg[i + 48];
#pragma GCC unroll 4
        for (uint32_t j = 2; j <= 5; ++j) {
            a = a + dst_reg[i + j * 32];
            a = a + dst_reg[i + j * 32 + 16];
        }
        dst_reg[i] = a;
    }
}
inline void first_pairs() { add_pairs_impl<true>(); }
inline void add_pairs() { add_pairs_impl<false>(); }

template <bool together, bool packed = false, bool folded = false>
inline void finish_stats([[maybe_unused]] uint32_t bands) {
    using namespace sfpi;
    static_assert(!folded || (together && packed));
#pragma GCC unroll 1
    for (uint32_t g = 0; g < bands; ++g) {
        vFloat a, b, z;
        if constexpr (together && !folded) {
            a = dst_reg[g];
            b = dst_reg[g + stat_stride];
            z = dst_reg[g + 2 * stat_stride];
            fold_three_lanes(a, b, z);
            // The packed tile holds all three reduction statistics.
            dst_reg[g] = a;
            dst_reg[g + stat_stride] = b;
            dst_reg[g + 2 * stat_stride] = z;
        } else if constexpr (!together) {
#pragma GCC unroll 1
            for (uint32_t s = 0; s < 3; ++s) {
                const uint32_t i = s * stat_stride + g;
                vFloat x = dst_reg[i];
                vFloat r = subvec_shflror1(subvec_shflror1(x));
                x = x + subvec_shflror1(subvec_shflror1(r));
                x = x + subvec_shflror1(subvec_shflror1(x));
                x = x + subvec_shflror1(x);
                dst_reg[i] = x;
            }
            a = dst_reg[g];
        }
        vFloat ia = _calculate_sqrt_body_<false, true, true>(a * (1.0f / 5120) + 1.e-6f);
        if constexpr (!together)
            b = dst_reg[g + stat_stride];
        vFloat ib = _calculate_sqrt_body_<false, true, true>(b * (1.0f / 5120) + 1.e-6f);
        if constexpr (!together)
            z = dst_reg[g + 2 * stat_stride];
        vFloat d = z * (ia * ib);
        vFloat mag = sfpi::abs(d);
        v_if(mag < 1.e-6f) { mag = 1.e-6f; }
        v_endif;
        vFloat m = _calculate_sqrt_body_<false, false, true>(mag);
        v_if(d < 0.0f) { m = -m; }
        v_endif;
        v_if(d == 0.0f) { m = 0.0f; }
        v_endif;
        dst_reg[packed ? 24 : 24 + g] = m;
    }
}

inline void gate_sigmoid(uint32_t bands) {
    using namespace sfpi;
#pragma GCC unroll 1
    for (uint32_t g = 0; g < bands; ++g) {
        vFloat m = dst_reg[24 + g];
        dst_reg[24 + g] = _sfpu_sigmoid_<true>(m);
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t bands = get_compile_time_arg_val(0) / 4;
    compute_kernel_hw_startup(9, 10);
    copy_init(9);
    MATH((ckernel::llk_math_sfpu_init_once()));
    constexpr uint32_t group = engram::RootLayout::pages;
    cb_wait_front(9, group);
    DeviceZoneScopedN("ENGRAM_REDUCE");
    tile_regs_acquire();
    copy_block(9, 0, 1, group);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::first_pairs, 0, VectorMode::None)));
    constexpr uint32_t limit = engram::RootLayout::total;
    for (uint32_t i = group; i < limit; i += group) {
        cb_wait_front(9, i + group);
        copy_block(9, i, 1, group);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::add_pairs, 0, VectorMode::None)));
    }
    rsqrt_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::finish_stats<false>, 0, VectorMode::None, bands)));
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gate_sigmoid, 0, VectorMode::None, bands)));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(10, 1);
    pack_tile(0, 10);
    cb_push_back(10, 1);
    tile_regs_release();
}
