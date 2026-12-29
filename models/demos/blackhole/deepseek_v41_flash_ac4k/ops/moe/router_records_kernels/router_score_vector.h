// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "router_bias_layout.h"
constexpr uint32_t router_active_face_vectors = 6;

// One face contains four four-row bands, with one SFPU vector per column parity.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// The binary SFPU ADD walks eight vector groups per face. Keep each group's
// accumulator in an SFPU register across all eight FP32 bank tiles.
sfpi_inline sfpi::vFloat sum_eight_value() {
    const auto position = [](uint32_t bank) { return 32 * bank; };
    sfpi::vFloat acc = sfpi::dst_reg[position(0)];
#pragma GCC unroll 7
    for (uint32_t bank = 1; bank < 8; ++bank) {
        sfpi::vFloat partial = sfpi::dst_reg[position(bank)];
        acc = acc + partial;
    }
    return acc;
}

sfpi_inline void sum_eight_at_position() { sfpi::dst_reg[0] = sum_eight_value(); }

// The same full-precision Blackhole bodies as the standalone tiles. DST 0
// holds the logit. The bias comes from DST 1 or the lower faces of DST 0.
template <uint32_t vectors, bool score_pass, uint32_t bias_offset = route_bias::lower_faces_vectors>
sfpi_inline void router_score_vectors() {
    constexpr uint32_t tile_stride = 32;
#ifdef MOE_WINDOW_ARG
#pragma GCC unroll 6
#endif
    for (uint32_t i = 0; i < vectors; ++i) {
        if constexpr (score_pass) {
            sfpi::vFloat score = _calculate_sqrt_body_<false, false, false>(sfpi::dst_reg[0]);
            sfpi::vFloat bias = sfpi::dst_reg[bias_offset];
            sfpi::dst_reg[0] = score;
            sfpi::dst_reg[2 * tile_stride] = score + bias;
        } else {
            // Save the sum for the identity branch of the native softplus.
            sum_eight_at_position();
            calculate_softplus_body<false, true>(1.0f, 1.0f, 20.0f);
        }
        sfpi::dst_reg++;
    }
    // Preserve the normal face traversal even when the last bands contain only padding.
    for (uint32_t i = vectors; i < 8; ++i) {
        sfpi::dst_reg++;
    }
}
#ifdef MOE_WINDOW_ARG
sfpi_inline void router_softplus_four() { router_score_vectors<2, false>(); }
sfpi_inline void router_softplus_eight() { router_score_vectors<4, false>(); }
sfpi_inline void router_score_four() { router_score_vectors<2, true>(); }
sfpi_inline void router_score_eight() { router_score_vectors<4, true>(); }
#endif
sfpi_inline void router_softplus_all() { router_score_vectors<router_active_face_vectors, false>(); }
sfpi_inline void router_score_and_rank() { router_score_vectors<router_active_face_vectors, true>(); }
}  // namespace ckernel::sfpu
#endif
