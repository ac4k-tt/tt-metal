// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
// One SFPLOAD addresses four rows, eight columns of the same parity.
// F0 and F1 are eight sfpi::dst_reg slots apart. Reduce across the two
// parities and the two faces, then across each eight-instance subvector.
inline sfpi::vFloat query_max(sfpi::vFloat a, sfpi::vFloat b) { return sfpi::max(a, b); }

template <int distance>
inline sfpi::vFloat query_rotate(sfpi::vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < distance; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

inline sfpi::vFloat round_projected(sfpi::vFloat x) {
    // Blackhole BF16 PACK rounds exact midpoints away from zero.
    return sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
}

inline sfpi::vFloat projected_value(int index) {
    sfpi::vFloat x = sfpi::dst_reg[index];
    return round_projected(x);
}

inline sfpi::vFloat query_abs(int index) {
    sfpi::vFloat x = sfpi::dst_reg[index];
    return sfpi::abs(x);
}

// x is a BF16 grid point. Keep the scaled magnitude and E2M1
// rounding in LREGs.
inline void query_apply(int index, sfpi::vFloat inv, sfpi::vFloat scale) {
    sfpi::vFloat x = projected_value(index);
    sfpi::vFloat m = sfpi::abs(x) * inv;
    // V0.28.2 fp4_grid_sfpu rounds each midpoint toward larger magnitude.
    sfpi::vFloat z = indexer_half_up(m);
    sfpi::dst_reg[index] = sfpi::copysgn(z * scale, x);
}

#ifndef QUERY_BANDS
#define QUERY_BANDS 8
#endif

inline void advance_band(int band) {
    sfpi::dst_reg += 2;
    if (band == 3) {
        // Move the base from band 4 of the upper faces to the lower
        // faces. INCRWC takes a signed four-bit increment (stride 2).
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) sfpi::dst_reg += 2;
    }
}

// As in mul_binary_tile<false> and addcmul_tile<BF16,true>, first
// round the cosine product to BF16/RNE and leave the MAD in FP32.
// The grid input observes the same BF16 PACK boundary for both paths.
inline sfpi::vFloat rotary_component(int i, sfpi::vFloat x, sfpi::vFloat y) {
    constexpr int offset = 64;  // raw[2:4], cos[4:6], sin[6:8]
    sfpi::vFloat cosine = sfpi::dst_reg[i + offset];
    sfpi::vFloat weighted = float32_to_bf16_rne(x * cosine);
    v_if(x == 0 || cosine == 0) { weighted = 0.0f; }
    v_endif;
    sfpi::vFloat sine = sfpi::dst_reg[i + 2 * offset];
    return y * sine + weighted;
}

inline void rotate_pairs() {
#pragma GCC unroll 0
    for (int band = 0; band < QUERY_BANDS; ++band) {
#pragma GCC unroll 2
        for (int i = 0; i < 16; i += 8) {
            sfpi::vFloat even = projected_value(i);
            sfpi::vFloat odd = projected_value(i + 1);
            sfpi::dst_reg[i] = rotary_component(i, even, -odd);
            sfpi::dst_reg[i + 1] = rotary_component(i + 1, odd, even);
        }
        advance_band(band);
    }
}

inline void quantize_register_tile() {
#pragma GCC unroll 0
    for (int band = 0; band < QUERY_BANDS; ++band) {
        constexpr int i = 0;
        sfpi::vFloat a = query_max(query_abs(i), query_abs(i + 1));
        a = query_max(a, query_max(query_abs(i + 8), query_abs(i + 9)));
        a = query_max(a, query_rotate<1>(a));
        a = query_max(a, query_rotate<2>(a));
        a = query_max(a, query_rotate<4>(a));
        // BF16 rounding is monotonic on finite magnitudes. Round the
        // maximum once instead of rounding each lane before reduction.
        a = round_projected(a);
        // For positive, normal BF16 a = m * 2^p, 1 <= m < 2. The
        // least exponent e with a <= 6 * 2^e is p - 2 + (m > 1.5).
        // Add one less than half a mantissa to carry only for strict >.
        a = sfpi::max(a, sfpi::vFloat(0x1.8p-124f));
        sfpi::vInt biased = sfpi::as<sfpi::vInt>((sfpi::as<sfpi::vUInt>(a) + 0x003fffff) >> 23);
        sfpi::vFloat inv = sfpi::setexp(1.0f, 256 - biased);
        sfpi::vFloat scale = sfpi::setexp(1.0f, biased - 2);
        query_apply(i, inv, scale);
        query_apply(i + 1, inv, scale);
        query_apply(i + 8, inv, scale);
        query_apply(i + 9, inv, scale);
        advance_band(band);
    }
}
}  // namespace ckernel::sfpu
#endif
