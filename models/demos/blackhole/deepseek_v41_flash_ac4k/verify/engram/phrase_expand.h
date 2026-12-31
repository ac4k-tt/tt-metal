// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "phrase_tiles.h"

namespace ckernel::sfpu {
template <uint32_t shift>
inline sfpi::vFloat expand_code(sfpi::vUInt word) {
    using namespace sfpi;
    if constexpr (shift != 0)
        word = word >> shift;
    vUInt mag = word & 255u;
    vUInt bits = (mag + 104u * 8) << 20;
    v_if(mag == 0u) { bits = 0u; }
    v_endif;
    return as<vFloat>(bits | ((word & 256u) << 23));
}

template <uint32_t groups, bool Short, bool Full = false>
inline void expand_phrase_words() {
    static_assert(groups == 1 || (groups == 2 && !Short));
    using namespace sfpi;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t base = engram::PhraseTiles<Short>::base(i);
        vFloat raw = dst_reg[128 + i];
        vUInt word = as<vUInt>(raw);
        if constexpr (!Full) {
            vFloat mask = dst_reg[160 + i % 2];
            word = word & as<vUInt>(mask);
        }
        dst_reg[base] = expand_code<0>(word);
        dst_reg[base + 2] = expand_code<9>(word);
        dst_reg[base + 4] = expand_code<18>(word);
        if constexpr (groups == 2) {
            raw = dst_reg[144 + i];
            word = as<vUInt>(raw);
            if constexpr (!Full) {
                vFloat mask = dst_reg[162 + i % 2];
                word = word & as<vUInt>(mask);
            }
            dst_reg[base + 6] = expand_code<0>(word);
            dst_reg[base + 16] = expand_code<9>(word);
            dst_reg[base + 18] = expand_code<18>(word);
        } else {
            dst_reg[base + 6] = 0.0f;
            if constexpr (!Short) {
                dst_reg[base + 16] = 0.0f;
                dst_reg[base + 18] = 0.0f;
            }
        }
        if constexpr (!Short) {
            dst_reg[base + 20] = 0.0f;
            dst_reg[base + 22] = 0.0f;
        }
    }
}

// SFPU vectors cover four rows of one column parity, not two complete
// rows. Compact at subvector boundaries after expanding into the four
// FP32 DST tiles. The output overwrites only already-consumed bands.
inline uint32_t phrase_band(uint32_t row) { return 16 * (row / 16) + 2 * ((row % 16) / 4); }

// Each source holds two faces, with one vector per column parity.
// Transpose the 4x4 subvector grids, select the two required row pairs
// and transpose back. Keep all eight LREGs private to this helper.
template <bool HighA, bool HighB>
__attribute__((noinline)) inline void gather_pairs(uint32_t a, uint32_t b, uint32_t dst) {
    using namespace sfpi;
    vFloat x0 = dst_reg[a], x1 = dst_reg[a + 1], x2 = dst_reg[a + 8], x3 = dst_reg[a + 9];
    vFloat y0 = dst_reg[b], y1 = dst_reg[b + 1], y2 = dst_reg[b + 8], y3 = dst_reg[b + 9];
    subvec_transp(x0, x1, x2, x3, y0, y1, y2, y3);
    vFloat r0 = HighA ? x2 : x0, r1 = HighA ? x3 : x1;
    vFloat r2 = HighB ? y2 : y0, r3 = HighB ? y3 : y1;
    vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
    subvec_transp(r0, r1, r2, r3, z0, z1, z2, z3);
    dst_reg[dst] = r0;
    dst_reg[dst + 1] = r1;
    dst_reg[dst + 8] = r2;
    dst_reg[dst + 9] = r3;
}

inline void copy_band(uint32_t src, uint32_t dst) {
    using namespace sfpi;
    vFloat a = dst_reg[src], b = dst_reg[src + 1], c = dst_reg[src + 8], d = dst_reg[src + 9];
    dst_reg[dst] = a;
    dst_reg[dst + 1] = b;
    dst_reg[dst + 8] = c;
    dst_reg[dst + 9] = d;
}

inline void expand_four_per_slot() {
    expand_phrase_words<2, false>();
#pragma GCC unroll 1
    for (uint32_t tile = 0; tile < 4; ++tile) {
        const uint32_t src = 32 * tile, dst = 16 * tile;
        copy_band(src, dst);
        gather_pairs<true, false>(src + 2, src + 4, dst + 2);
        copy_band(src + 6, dst + 4);
        gather_pairs<true, false>(src + 16, src + 18, dst + 6);
    }
}

// When each slot contributes four rows, masking leaves rows 6,7 in
// the last two subvectors of the middle field and rows 8,9 in the
// first two of the high field. They never have nonzero codes in the
// same lane. Merge before decoding, including the sign of signed zero.
inline sfpi::vFloat four_band(uint32_t src, uint32_t dst, uint32_t mask) {
    using namespace sfpi;
    vFloat raw = dst_reg[src], active = dst_reg[mask];
    vUInt word = as<vUInt>(raw) & as<vUInt>(active);
    dst_reg[dst] = expand_code<0>(word);
    return expand_code<9>(word | (word >> 9));
}

// The full eight-LREG transpose cannot coexist with invariants from a
// surrounding loop. Pass only a scalar face ID across the call boundary.
__attribute__((noinline)) inline void compact_face(uint32_t face) {
    using namespace sfpi;
    const uint32_t src = 128 + 2 * face, dst = 8 * face;
    vFloat a = four_band(src, dst, 160), b = four_band(src + 1, dst + 1, 161);
    vFloat c = four_band(src + 16, dst + 4, 162), d = four_band(src + 17, dst + 5, 163);
    vFloat z0 = a, z1 = b, z2 = c, z3 = d;
    subvec_transp(a, b, c, d, z0, z1, z2, z3);
    vFloat t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    subvec_transp(c, d, z0, z1, t0, t1, t2, t3);
    dst_reg[dst + 2] = c;
    dst_reg[dst + 3] = d;
    dst_reg[dst + 6] = z0;
    dst_reg[dst + 7] = z1;
}

inline void expand_four_compact() {
#pragma GCC unroll 1
    for (uint32_t face = 0; face < 8; ++face) compact_face(face);
}

// With four live rows in every slot, each set of 12 wire rows maps to
// 0..3 and 6..9. Transpose the raw words first, so whole vectors come
// from a single field. Bits for rows 4,5,10,11 can have any value.
__attribute__((noinline)) inline void direct_face(uint32_t face) {
    using namespace sfpi;
    const uint32_t src = 128 + 2 * face, dst = 8 * face;
    vFloat a = dst_reg[src], b = dst_reg[src + 1], c = dst_reg[src + 16], d = dst_reg[src + 17];
    dst_reg[dst] = expand_code<0>(as<vUInt>(a));
    dst_reg[dst + 1] = expand_code<0>(as<vUInt>(b));
    dst_reg[dst + 4] = expand_code<0>(as<vUInt>(c));
    dst_reg[dst + 5] = expand_code<0>(as<vUInt>(d));
    vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
    subvec_transp(a, b, c, d, z0, z1, z2, z3);
    // For r=2,3 use r+4. For r=0,1 use r+8. Decode after selection
    // so no invalid row can leak into a live sign or magnitude.
    vFloat r0 = expand_code<9>(as<vUInt>(c)), r1 = expand_code<9>(as<vUInt>(d));
    vFloat r2 = expand_code<18>(as<vUInt>(a)), r3 = expand_code<18>(as<vUInt>(b));
    vFloat t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    subvec_transp(r0, r1, r2, r3, t0, t1, t2, t3);
    dst_reg[dst + 2] = r0;
    dst_reg[dst + 3] = r1;
    dst_reg[dst + 6] = r2;
    dst_reg[dst + 7] = r3;
}

inline void expand_four_direct() {
#pragma GCC unroll 1
    for (uint32_t face = 0; face < 8; ++face) direct_face(face);
}

// Missing pairs select the known-zero band at row 24. Keep the compact
// destination contiguous even for two disjoint six-row slots.
inline void expand_live_slots(uint32_t mask, uint32_t rows) {
    expand_phrase_words<2, false>();
    uint32_t source[8] = {24, 24, 24, 24, 24, 24, 24, 24};
    uint32_t n = 0;
    for (uint32_t u = 0; u < 4; ++u) {
        if (mask & (1u << u))
            for (uint32_t i = 0; i < rows; i += 2) source[n++] = 6 * u + i;
    }
#pragma GCC unroll 1
    for (uint32_t tile = 0; tile < 4; ++tile) {
#pragma GCC unroll 1
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t r = source[2 * g], s = source[2 * g + 1];
            const uint32_t a = 32 * tile + phrase_band(r), b = 32 * tile + phrase_band(s);
            const uint32_t dst = 16 * tile + 2 * g;
            if (r == 24 || (!(r & 2) && s == r + 2))
                copy_band(a, dst);
            else if (r & 2) {
                if (s & 2)
                    gather_pairs<true, true>(a, b, dst);
                else
                    gather_pairs<true, false>(a, b, dst);
            } else {
                if (s & 2)
                    gather_pairs<false, true>(a, b, dst);
                else
                    gather_pairs<false, false>(a, b, dst);
            }
        }
    }
}
}  // namespace ckernel::sfpu
