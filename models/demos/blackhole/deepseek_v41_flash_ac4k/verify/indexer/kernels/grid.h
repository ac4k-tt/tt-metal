// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// E2M1 and E8M0 semantics from tt/pf_kernels/fp4_sfpu.h. Both outputs
// share one reduction. For each j, DST[j+2] is 64 sfpi dst rows away.
#if defined(TRISC_MATH)
#include "sfpi.h"

namespace ckernel::sfpu {
inline void query_scales() {
    for (int i = 0; i < 8; ++i) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        v_if(a < 0x1.8p-124f) { a = 0x1.8p-124f; }
        v_endif;
        sfpi::vFloat v = a * 0.16666667163372040f;
        sfpi::vInt e = sfpi::exexp(v);
        v_if(sfpi::setexp(v, 127) > 1.0f) { e += 1; }
        v_endif;
        sfpi::dst_reg[0] = sfpi::setexp(1.0f, 127 - e);
        sfpi::dst_reg[64] = sfpi::setexp(1.0f, e + 127);
        sfpi::dst_reg++;
    }
}

// Between 1 and 6 retain one mantissa bit, rounding exact midpoints up. Translating
// [0,1) to [1,2) gives exactly the required 0, 1/2 and 1 subrange.
// The magnitude came from BF16 times an exact reciprocal power of two.
// The scale is in the same lane of the second DST tile pair.
inline sfpi::vFloat indexer_half_up(sfpi::vFloat m) {
    sfpi::vFloat shift = 0.0f;
    v_if(m < 1.0f) { shift = 1.0f; }
    v_endif;
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(m + shift);
    bits = (bits + 0x200000) & 0xffc00000;
    return sfpi::as<sfpi::vFloat>(bits) - shift;
}

inline void query_grid_and_scale() {
    for (int i = 0; i < 8; ++i) {
        sfpi::vFloat y = sfpi::dst_reg[0];
        sfpi::vFloat m = sfpi::abs(y);
        sfpi::vFloat scale = sfpi::dst_reg[64];
        sfpi::vFloat z = indexer_half_up(m);
        sfpi::dst_reg[0] = sfpi::copysgn(z * scale, y);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
