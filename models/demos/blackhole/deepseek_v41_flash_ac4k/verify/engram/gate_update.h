// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gate_padding.h"
#include "gate_packet.h"

namespace ckernel::sfpu {
// Four X tiles plus the usual gate tile leave three FP32 DST slots.
// When the gate occupies unused X rows the other four slots all hold V.
template <uint32_t values_per_call, bool in_x = false, bool folded = engram::folded_kv>
inline void update_values(uint32_t bands, uint32_t x_base) {
    static_assert(!folded || values_per_call == 4);
    static_assert(values_per_call == 1 || values_per_call == 2 || (in_x && values_per_call == 4));
    using namespace sfpi;
    constexpr uint32_t gate_base = 4 * 32, v_base = (in_x ? 4 : 5) * 32;
    const auto apply_band = [&](uint32_t g) __attribute__((always_inline)) {
#ifdef ENGRAM_TWIN
        const uint32_t standard = gate_base + 24 + g + (g >= 3);
#else
        const uint32_t standard = gate_base + 24 + g;
#endif
        vFloat gate = dst_reg[in_x ? engram::gate_slot(g) : standard];
        // Resolve every tile and face offset at compile time, including
        // the second eight vectors of the four-value specialization.
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 4 * values_per_call; ++i) {
            const uint32_t p = (i / 4) * 32 + (g / 4) * 16 + (g % 4) * 2 + (i % 4 / 2) * 8 + i % 2;
            const uint32_t vp = folded ? engram::kv_vector(bands, p) : p;
            vFloat x = dst_reg[x_base + p], v = dst_reg[v_base + vp];
            dst_reg[x_base + p] = x + gate * v;
        }
    };
    constexpr bool unroll_bands = values_per_call == 4;
    // Keep offsets constant for the four-tile path. With dynamic bands
    // SFPI 7.89 fails its rvtt_synth_renumber pass on the B8 kernel.
    if constexpr (unroll_bands) {
#pragma GCC unroll 6
        for (uint32_t g = 0; g < bands; ++g) apply_band(g);
    } else {
#pragma GCC unroll 1
        for (uint32_t g = 0; g < bands; ++g) apply_band(g);
    }
    if constexpr (in_x) {
        // A padded shard store can include these slots. Clear the whole
        // transferred region after its last use, including the fourth vector.
        if (x_base + 32 * values_per_call == 128) {
            vFloat zero = 0.0f;
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                dst_reg[20 + i] = zero;
                if (bands == 6)
                    dst_reg[28 + i] = zero;
            }
        }
    }
}
}  // namespace ckernel::sfpu
