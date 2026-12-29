// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(TRISC_MATH)
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"

namespace ckernel::sfpu {
template <bool Round, uint32_t Tiles = 2, uint32_t Rows = 32>
inline void rotate_pairs() {
    using namespace sfpi;
    // One or two tiles, even/odd lanes in adjacent SFPU vectors.
    // Their angle tiles are at DST2 and DST3 in exactly the same layout.
    // Each face has four adjacent pairs of SFPU vectors. The bottom
    // faces start at pair 8. Only B16 uses the first eight bottom rows.
    for (uint32_t pair = 0; pair < Tiles * 16; ++pair) {
        if constexpr (Rows < 32) {
            if (pair >= 8 && (Rows <= 12 || pair % 8 >= 6)) {
                dst_reg++;
                dst_reg++;
                continue;
            }
        }
        vFloat a = dst_reg[0], b = dst_reg[1];
        if constexpr (Round) {
            a = float32_to_bf16_rne(a);
            b = float32_to_bf16_rne(b);
        }
        const vFloat c = dst_reg[64], s = dst_reg[65];
        dst_reg[0] = float32_to_bf16_rne(a * c - b * s);
        dst_reg[1] = float32_to_bf16_rne(b * c + a * s);
        dst_reg++;
        dst_reg++;
    }
}
// One KV row occupies 16 vectors. Preserve the rounded kvn at DST0
// and place its final rotated pair at the same offset in DST1. The
// two coefficient vectors start at offset 14 in DST3.
inline void rotate_kv() {
    using namespace sfpi;
    const vFloat a = dst_reg[14], b = dst_reg[15];
    const vFloat c = dst_reg[110], s = dst_reg[111];
    dst_reg[46] = float32_to_bf16_rne(a * c - b * s);
    dst_reg[47] = float32_to_bf16_rne(b * c + a * s);
}
}  // namespace ckernel::sfpu
#endif
