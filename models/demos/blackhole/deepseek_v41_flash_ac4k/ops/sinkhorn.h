// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared SFPU layout and normalization for Attention Front and FFN Front.
#ifdef TRISC_MATH
#include "ckernel_sfpu_recip.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
sfpi_inline void transpose_four(sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& c, sfpi::vFloat& d) {
    // SFPTRANSP writes all eight LREGs. The second group is unused.
    sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
}

inline void prepare_mix() {
    // After transpose, vectors 0/2 hold gate values. Each comb vector
    // holds four columns of one matrix row, with token t at lane t.
    sfpi::vFloat a = sfpi::dst_reg[4], b = sfpi::dst_reg[6];
    sfpi::vFloat c = sfpi::dst_reg[16], d = sfpi::dst_reg[18];
    transpose_four(a, b, c, d);
    sfpi::dst_reg[32] = a;
    sfpi::dst_reg[33] = b;
    sfpi::dst_reg[34] = c;
    sfpi::dst_reg[35] = d;
    // The previous CB_SKIN -> copy_tile path discarded 13 low mantissa bits
    // before exp. Preserve that boundary without an intermediate pack/unpack.
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        sfpi::vUInt v = sfpi::dst_reg[32 + i];
        sfpi::dst_reg[32 + i] = v & 0xffffe000u;
    }
}

template <bool first>
sfpi_inline void normalize4(sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& c, sfpi::vFloat& d) {
    sfpi::vFloat sum = ((a + b) + c) + d;
    if constexpr (!first) {
        sum = sum + sfpi::vConstFloatPrgm1;
    }
    const sfpi::vFloat r = sfpu_reciprocal_iter<2>(sum);
    if constexpr (first) {
        a = a * r + sfpi::vConstFloatPrgm1;
        b = b * r + sfpi::vConstFloatPrgm1;
        c = c * r + sfpi::vConstFloatPrgm1;
        d = d * r + sfpi::vConstFloatPrgm1;
    } else {
        a = a * r;
        b = b * r;
        c = c * r;
        d = d * r;
    }
    transpose_four(a, b, c, d);
}

inline void register_sinkhorn(uint32_t iters, uint32_t eps_bits) {
    // SFPTRANSP clobbers both LREG groups. Keep epsilon in the programmable
    // constant bank alongside the reciprocal's 2.0 in slot 0.
    sfpi::vConstFloatPrgm1 = Converter::as_float(eps_bits);
    sfpi::vFloat a = sfpi::dst_reg[0], b = sfpi::dst_reg[1];
    sfpi::vFloat c = sfpi::dst_reg[2], d = sfpi::dst_reg[3];
    const uint32_t steps = 2 * iters;
    normalize4<true>(a, b, c, d);
#pragma GCC unroll 1
    for (uint32_t i = 1; i < steps; ++i) {
        normalize4<false>(a, b, c, d);
    }
    sfpi::dst_reg[0] = a;
    sfpi::dst_reg[1] = b;
    sfpi::dst_reg[2] = c;
    sfpi::dst_reg[3] = d;
}

inline void append_gates() {
    sfpi::vFloat pre = sfpi::dst_reg[0], post = sfpi::dst_reg[2];
    sfpi::dst_reg[36] = pre;
    sfpi::dst_reg[37] = post;
}
}  // namespace ckernel::sfpu
#endif
