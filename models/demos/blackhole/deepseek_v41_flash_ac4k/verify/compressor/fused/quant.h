// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int Shift>
sfpi_inline sfpi::vFloat rotate_lanes(sfpi::vFloat v) {
#pragma GCC unroll 4
    for (int i = 0; i < Shift; ++i) v = sfpi::subvec_shflror1(v);
    return v;
}

sfpi_inline sfpi::vFloat larger(sfpi::vFloat a, sfpi::vFloat b) { return sfpi::max(a, b); }

// BF16 input is exactly representable in DST. Use BF16 integer distances
// to the block's power of two. Above the unit, keep one mantissa bit
// with a half-ULP bias of 32 (V0.28.2 rounds midpoint magnitudes up). Below
// it, E2M1 has only zero and a half, with exact ties at 0.25 and 0.75.
sfpi_inline sfpi::vFloat quantize_lane(sfpi::vFloat v, sfpi::vInt scale) {
    using namespace sfpi;
    const vInt bits = as<vInt>(setsgn(v, 0)) >> 16;
    const vInt d = bits - scale;
    vInt out = (bits + 32) & 0x7fc0;
    v_if(d < 0) { out = scale; }
    v_endif;
    v_if(d < -64) { out = scale - 128; }
    v_endif;
    v_if(d < -256) { out = 0; }
    v_endif;
    return as<vFloat>((as<vUInt>(v) & 0x80000000u) | as<vUInt>(out << 16));
}

// One adjacent pair of SFPU vectors contains four 16-element face rows.
// Reduce parity, then the eight instances, finally two pairs of physical
// lanes. This leaves two independent scales per 64 consecutive columns.
template <int In, int Out>
inline void fp4_blocks() {
    using namespace sfpi;
    vFloat a = larger(setsgn(vFloat(dst_reg[In]), 0), setsgn(vFloat(dst_reg[In + 1]), 0));
    a = larger(a, rotate_lanes<1>(a));
    a = larger(a, rotate_lanes<2>(a));
    a = larger(a, rotate_lanes<4>(a));
    vFloat b = a, c = a, d = a;
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    subvec_transp(a, b, c, d, e, f, g, h);
    vFloat peak = larger(a, b);
    const vFloat upper = larger(c, d);
    v_if(vConstTileId >= 32) { peak = upper; }
    v_endif;
    // Bump the scale only above the exact 1.5 mantissa boundary.
    vInt scale_exp = ((as<vInt>(peak) + 0x3fffff) >> 23) - 2;
    v_if(scale_exp < 1) { scale_exp = 1; }
    v_endif;
    const vInt scale = scale_exp << 7;
    dst_reg[Out] = quantize_lane(dst_reg[In], scale);
    dst_reg[Out + 1] = quantize_lane(dst_reg[In + 1], scale);
}
inline void quantize_key() {
    fp4_blocks<0, 32>();
    fp4_blocks<4, 34>();
}
}  // namespace ckernel::sfpu
#endif
