// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"
#ifndef CP_FOLD
#define CP_FOLD 0
#endif

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "quant.h"
#if CP_FOLD
#include "ckernel_sfpu_sigmoid.h"
#endif

namespace ckernel::sfpu {
// Each row has one 32-lane sum. Reduce the four sub-vectors, then the
// eight instances. Broadcast one fixed tree result to avoid lane drift.
sfpi_inline sfpi::vFloat sum_row(sfpi::vFloat a) {
    using namespace sfpi;
    vFloat b = a, c = a, d = a;
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    subvec_transp(a, b, c, d, e, f, g, h);
    vFloat s = (a + b) + (c + d);
    s = s + rotate_lanes<1>(s);
    s = s + rotate_lanes<2>(s);
    s = s + rotate_lanes<4>(s);
    v_if((vConstTileId & 14) != 14) { s = 0.0f; }
    v_endif;
    s = s + rotate_lanes<1>(s);
    s = s + rotate_lanes<2>(s);
    return s + rotate_lanes<4>(s);
}

#if CP_FOLD
// Current (V,S), gamma, cos+sin and previous (V,S) occupy four FP32
// DST tiles. Preserve the BF16 boundary without a separate pack/unpack.
inline void interpolate_row() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (int j = 0; j < 16; ++j) {
        const vFloat sp = dst_reg[112 + j], s = dst_reg[16 + j];
        const vFloat gate = _sfpu_sigmoid_<true>(sp - s);
        const vFloat vp = dst_reg[96 + j], v = dst_reg[j];
        // Match the original FP32 -> BF16 PACK, including halfway
        // values. Leave both RMSNorm and RoPE rounding unchanged.
        const vFloat mixed = (vp - v) * gate + v;
        dst_reg[j] = as<vFloat>((as<vUInt>(mixed) + 0x8000u) & 0xffff0000u);
    }
}
#endif
template <int N>
inline void normalize_rotate() {
    using namespace sfpi;
    vFloat s0 = 0.0f, s1 = 0.0f;
    for (uint32_t i = 0; i < N; i += 2) {
        const vFloat x = dst_reg[i], y = dst_reg[i + 1];
        s0 = x * x + s0;
        s1 = y * y + s1;
    }
    const vFloat mean = sum_row(s0 + s1) * (1.0f / (N * 32));
    const vFloat inv = _calculate_sqrt_body_<false, true>(mean + 1.0e-20f);
    for (uint32_t i = 0; i < N; ++i) {
        const vFloat v = dst_reg[i], gain = dst_reg[32 + i];
        dst_reg[i] = float32_to_bf16_rne((v * inv) * gain);
    }
    // Two vectors are the even and odd components of the final 64
    // columns. Keep the original row for WiK and append the rotated pair.
    const vFloat a = dst_reg[N - 2], b = dst_reg[N - 1];
#if CP_FOLD
    const vFloat c = dst_reg[64], s = dst_reg[N == 16 ? 66 : 96];
#else
    const vFloat c = dst_reg[64], s = dst_reg[96];
#endif
    dst_reg[N] = float32_to_bf16_rne(float32_to_bf16_rne(a * c) - b * s);
    dst_reg[N + 1] = float32_to_bf16_rne(float32_to_bf16_rne(b * c) + a * s);
}
template <int N>
inline void transform() {
    normalize_rotate<N>();
    if constexpr (N == 4)
        quantize_key();
}
}  // namespace ckernel::sfpu
#endif

template <int N>
inline void row() {
    tile_regs_acquire();
    // Scale and angle operands are invariant while the row is in flight.
    for (uint32_t i = 0; i < (CP_FOLD && N == 16 ? 2 : 3); ++i) copy_tile(3, i + (N == 16 ? 0 : 3), 1 + i);
#if CP_FOLD
    if constexpr (N == 16) {
        reconfig_data_format_srca(3, 0);
        copy_init(0);
        cb_wait_front(0, 2);
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 3);
        cb_wait_front(4, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::interpolate_row, 0, VectorMode::None)));
        reconfig_data_format_srca(0, 3);
        copy_init(3);
        rsqrt_tile_init();
    } else
#endif
    {
        cb_wait_front(4, 1);
        copy_tile(4, 0, 0);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::transform<N>, 0, VectorMode::None)));
    tile_regs_commit();
    cb_reserve_back(2, 1);
    tile_regs_wait();
    pack_tile(0, 2);
    if constexpr (N == 4) {
        cb_reserve_back(5, 1);
        pack_reconfig_data_format(2, 5);
        pack_tile(1, 5);
        cb_push_back(5, 1);
    }
    tile_regs_release();
    cb_push_back(2, 1);
    cb_pop_front(4, 1);
}
void kernel_main() {
    compute_kernel_hw_startup(4, 4, 2);
    cb_wait_front(18, 1);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(18, 0)))
        return;
    copy_init(4);
#if CP_FOLD
    sigmoid_tile_init();
#else
    rsqrt_tile_init();
#endif
    cb_wait_front(3, 6);
    row<16>();
    row<4>();
}
