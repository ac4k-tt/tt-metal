// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "gate_partials.h"

// Nine independent vectors per partial. For a fixed four-token band,
// interleave the three statistics without reordering columns in any sum.
namespace ckernel::sfpu {
struct PartialLanes {
    static inline void apply(sfpi::vFloat&, sfpi::vFloat&, sfpi::vFloat&) {}
};

template <bool first, typename Layout = engram::RootLayout, typename Lanes = PartialLanes>
inline void reduce_three_stats() {
    using namespace sfpi;
#pragma GCC unroll 3
    for (uint32_t g = 0; g < 3; ++g) {
        vFloat x = dst_reg[g + 32];
        vFloat k = dst_reg[g + 35];
        vFloat z = dst_reg[g + 38];
        if constexpr (!first) {
            vFloat xx = dst_reg[g];
            vFloat kk = dst_reg[g + 3];
            vFloat zz = dst_reg[g + 6];
            x = xx + x;
            k = kk + k;
            z = zz + z;
        }
#pragma GCC unroll 19
        for (uint32_t col = 1; col < Layout::width; ++col) {
            const uint32_t i = Layout::vector(col) + g;
            vFloat xx = dst_reg[i];
            vFloat kk = dst_reg[i + 3];
            vFloat zz = dst_reg[i + 6];
            x = x + xx;
            k = k + kk;
            z = z + zz;
        }
        // On the last batch each token's eight lanes can be folded while
        // all three fully accumulated statistics are still in registers.
        Lanes::apply(x, k, z);
        dst_reg[g] = x;
        dst_reg[g + 3] = k;
        dst_reg[g + 6] = z;
    }
}

template <bool first, typename Layout = engram::RootLayout>
inline void reduce_compact() {
    using namespace sfpi;
#pragma GCC unroll 9
    for (uint32_t i = 0; i < 9; ++i) {
        vFloat a = dst_reg[32 + i];
        if constexpr (!first) {
            vFloat carry = dst_reg[i];
            a = carry + a;
        }
#pragma GCC unroll 19
        for (uint32_t col = 1; col < Layout::width; ++col) {
            a = a + dst_reg[Layout::vector(col) + i];
        }
        dst_reg[i] = a;
    }
}
}  // namespace ckernel::sfpu
