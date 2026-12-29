// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "gate_packet.h"

namespace ckernel::sfpu {
// A vector covers four rows and one parity of eight face columns. Keep
// intact 32x32 tiles for X and K in L1. Only X*w in FP32 DST is compact.
template <uint32_t bands, bool reuse = false>
constexpr uint32_t xw_address(uint32_t tile, uint32_t g, uint32_t s) {
    static_assert(bands == 3 || bands == 6);
    if constexpr (bands == 3) {
        // The bottom two faces in each of tiles 0 and 1 are free.
        return (tile % 2) * 32 + (tile / 2) * 16 + 2 * g + s;
    } else {
        // Tiles 0..2 each have room for the last two four-row bands.
        if (tile == 3) {
            // The last four vectors of each tile still carry w while
            // visiting bands 0..2. Only bands 3..5 can reuse them.
            if constexpr (reuse)
                return (g % 3) * 32 + 20 + (g / 3) * 8 + (s / 8) * 2 + s % 2;
            return (g / 2) * 32 + 20 + 2 * (g % 2) + s;
        }
        return tile * 32 + (g / 4) * 16 + 2 * (g % 4) + s;
    }
}

template <uint32_t bands>
constexpr uint32_t partial_address(uint32_t g) {
    // Same two 10-vector intervals consumed by the paired reduction.
    return (bands == 3 ? 2 : 3) * 32 + g + (g >= 3 ? 7 : 0);
}

template <uint32_t bands>
inline void prepare_compact(uint32_t h) {
    using namespace sfpi;
#pragma GCC unroll 6
    for (uint32_t g = 0; g < bands; ++g) {
        vFloat a = 0.0f;
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t tile = i / 4, s = (i % 4 / 2) * 8 + i % 2;
            const uint32_t p = tile * 32 + (g / 4) * 16 + 2 * (g % 4) + s;
            vFloat x = dst_reg[p], w = dst_reg[160 + h * 16 + tile * 2 + s];
            a = a + x * x;
            dst_reg[xw_address<bands>(tile, g, s)] = x * w;
        }
        // Offsets 0,1,2 and 10,11,12 in the last input tile only
        // replace already consumed X vectors, even at 24 rows.
        dst_reg[partial_address<bands>(g)] = a;
    }
}

// Both streams use the same straight-line body. The second stream
// runs first. Its prologue copies the upper 16 weight vectors to the
// lower half of the temporary DST tile. CB2 is immutable, so the normal
// copy_tile from CB2 restores the original lower half for stream zero.
template <uint32_t bands>
[[gnu::noinline, gnu::noclone]] void prepare_shared(uint32_t h) {
    using namespace sfpi;
    if (h) {
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 16; ++i) {
            vFloat w = dst_reg[176 + i];
            dst_reg[160 + i] = w;
        }
    }
    prepare_compact<bands>(0);
}

// With three independent a chains one w operand serves 12 rows. Keep
// each chain in the same tile/face/parity order as prepare_compact.
template <uint32_t bands, uint32_t first, bool embedded, bool keep = false>
inline __attribute__((always_inline)) void prepare_three() {
    static_assert(first == 0 || (first == 3 && bands == 6));
    using namespace sfpi;
    vFloat a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t tile = i / 4, s = (i % 4 / 2) * 8 + i % 2;
        const uint32_t wi = tile * 2 + s;
        // The existing 2048-byte half page is split in order. The
        // fourth X tile carries both right-face weights for tiles 2,3.
        vFloat w = dst_reg[embedded ? 32 * (wi / 4) + 28 + wi % 4 : 160 + wi];
        constexpr uint32_t g0 = first, g1 = first + 1, g2 = first + 2;
        vFloat x = dst_reg[tile * 32 + (g0 / 4) * 16 + 2 * (g0 % 4) + s];
        a0 = a0 + x * x;
        dst_reg[xw_address<bands, true>(tile, g0, s)] = x * w;
        x = dst_reg[tile * 32 + (g1 / 4) * 16 + 2 * (g1 % 4) + s];
        a1 = a1 + x * x;
        dst_reg[xw_address<bands, true>(tile, g1, s)] = x * w;
        x = dst_reg[tile * 32 + (g2 / 4) * 16 + 2 * (g2 % 4) + s];
        a2 = a2 + x * x;
        dst_reg[xw_address<bands, true>(tile, g2, s)] = x * w;
    }
    if constexpr (keep) {
        static_assert(bands == 3 && embedded);
        dst_reg[32 + 6] = a0;
        dst_reg[32 + 7] = a1;
        dst_reg[32 + 14] = a2;
    } else {
        dst_reg[partial_address<bands>(first)] = a0;
        dst_reg[partial_address<bands>(first + 1)] = a1;
        dst_reg[partial_address<bands>(first + 2)] = a2;
    }
}

template <uint32_t bands, bool embedded>
[[gnu::noinline, gnu::noclone]] void prepare_reuse(uint32_t h) {
    using namespace sfpi;
    if constexpr (!embedded) {
        if (h) {
#pragma GCC unroll 16
            for (uint32_t i = 0; i < 16; ++i) {
                vFloat w = dst_reg[176 + i];
                dst_reg[160 + i] = w;
            }
        }
    }
    prepare_three<bands, 0, embedded>();
    if constexpr (bands == 6)
        prepare_three<bands, 3, embedded>();
}

template <uint32_t bands, uint32_t begin, uint32_t count, bool reuse = false, bool folded = engram::folded_kv>
inline void compact_keys() {
    static_assert(!folded || count == 4);
    static_assert((begin == 0 && count == 4) || ((begin == 0 || begin == 2) && count == 2));
    using namespace sfpi;
#pragma GCC unroll 6
    for (uint32_t g = 0; g < bands; ++g) {
        const uint32_t base = partial_address<bands>(g);
        vFloat b = 0.0f, z = 0.0f;
        if constexpr (begin != 0) {
            b = dst_reg[base + 3];
            z = dst_reg[base + 6];
        }
#pragma GCC unroll 16
        for (uint32_t i = 0; i < count * 4; ++i) {
            const uint32_t tile = i / 4, s = (i % 4 / 2) * 8 + i % 2;
            const uint32_t p = tile * 32 + (g / 4) * 16 + 2 * (g % 4) + s;
            const uint32_t kp = folded ? engram::kv_vector(bands, p) : p;
            vFloat xw = dst_reg[xw_address<bands, reuse>(tile + begin, g, s)], key = dst_reg[128 + kp];
            b = b + key * key;
            z = z + xw * key;
        }
        dst_reg[base + 3] = b;
        dst_reg[base + 6] = z;
    }
}

// One full DST acquisition for both streams. Relative offsets are in
// 32-lane vectors. T12 uses the same body at DST tile offsets 0 and 2.
[[gnu::noinline, gnu::noclone]] inline void keep_short_x() { prepare_three<3, 0, true, true>(); }

inline void keep_both_norms() {
    using namespace sfpi;
    // T24: X*w lives in tiles 0..2 (stream 1) and 4..6 (stream 0).
    // Store both norms in tile 3 to free tile 7 for a succession of K.
#pragma GCC unroll 6
    for (uint32_t g = 0; g < 6; ++g) {
        constexpr uint32_t half = 4 * 32;
        const uint32_t slot = partial_address<6>(g);
        vFloat second = dst_reg[slot];
        dst_reg[96 + 20 + g] = second;
        vFloat first = dst_reg[half + slot];
        dst_reg[slot] = first;
    }
}

template <uint32_t tile>
inline void keep_first_key() {
    static_assert(tile < 4);
    using namespace sfpi;
#pragma GCC unroll 6
    for (uint32_t g = 0; g < 6; ++g) {
        const uint32_t base = partial_address<6>(g);
        vFloat b = 0.0f, z = 0.0f;
        if constexpr (tile != 0) {
            b = dst_reg[base + 3];
            z = dst_reg[base + 6];
        }
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t s = (i / 2) * 8 + i % 2;
            vFloat key = dst_reg[224 + (g / 4) * 16 + (g % 4) * 2 + s];
            vFloat xw = dst_reg[128 + xw_address<6, true>(tile, g, s)];
            b = b + key * key;
            z = z + xw * key;
        }
        dst_reg[base + 3] = b;
        dst_reg[base + 6] = z;
    }
}

template <uint32_t bands>
[[gnu::noinline, gnu::noclone]] void finish_held_keys() {
    static_assert(bands == 3 || bands == 6);
    using namespace sfpi;
    constexpr uint32_t keys = bands == 3 ? 64 : 128;
#pragma GCC unroll 6
    for (uint32_t g = 0; g < bands; ++g) {
        vFloat b = 0.0f, z = 0.0f;
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t tile = i / 4, s = (i % 4 / 2) * 8 + i % 2;
            vFloat xw = dst_reg[xw_address<bands, true>(tile, g, s)];
            vFloat key = dst_reg[keys + 32 * tile + (g / 4) * 16 + 2 * (g % 4) + s];
            b = b + key * key;
            z = z + xw * key;
        }
        // The first two slots of each four-row band of tile zero
        // have already been consumed. For g=4,5 reuse bands 0 and 1.
        dst_reg[2 * g] = b;
        dst_reg[2 * g + 1] = z;
    }
    // Only after every K read, replace the first rows of relative
    // tile 4 with the standard paired CB3 record, preserving h0.
#pragma GCC unroll 6
    for (uint32_t g = 0; g < bands; ++g) {
        const uint32_t norm = bands == 3 ? 32 + (g < 2 ? 6 + g : 14) : 96 + 20 + g;
        const uint32_t out = 128 + g + (g >= 3 ? 7 : 0);
        vFloat a = dst_reg[norm], b = dst_reg[2 * g], z = dst_reg[2 * g + 1];
        dst_reg[out] = a;
        dst_reg[out + 3] = b;
        dst_reg[out + 6] = z;
    }
}
}  // namespace ckernel::sfpu
