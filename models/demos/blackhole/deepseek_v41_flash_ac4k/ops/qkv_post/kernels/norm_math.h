// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"

namespace ckernel::sfpu {
template <int Shift>
sfpi_inline sfpi::vFloat rotate_instances(sfpi::vFloat v) {
#pragma GCC unroll 4
    for (int i = 0; i < Shift; ++i) v = sfpi::subvec_shflror1(v);
    return v;
}

// One FP32 sum for the whole segment. Collapse the four physical lanes
// first, then reduce the eight instances in a tree. Broadcast only the
// last instance so every output column uses the same rounding order.
sfpi_inline sfpi::vFloat sum_lanes(sfpi::vFloat a) {
    using namespace sfpi;
    vFloat b = a, c = a, d = a;
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    subvec_transp(a, b, c, d, e, f, g, h);
    vFloat sum = (a + b) + (c + d);
    sum = sum + rotate_instances<1>(sum);
    sum = sum + rotate_instances<2>(sum);
    sum = sum + rotate_instances<4>(sum);
    v_if((vConstTileId & 14) != 14) { sum = 0.0f; }
    v_endif;
    sum = sum + rotate_instances<1>(sum);
    sum = sum + rotate_instances<2>(sum);
    return sum + rotate_instances<4>(sum);
}

inline void normalize_row(uint32_t kv) {
    using namespace sfpi;
    const uint32_t vectors = kv ? 16 : 40;
    vFloat a = 0.0f, b = 0.0f;
    for (uint32_t i = 0; i < vectors; i += 2) {
        const vFloat x = dst_reg[i], y = dst_reg[i + 1];
        a = x * x + a;
        b = y * y + b;
    }
    const vFloat ss = sum_lanes(a + b);
    const vFloat mean = ss * (kv ? 1.0f / 512 : 1.0f / 1280);
    const vFloat inv = _calculate_sqrt_body_<false, true>(mean + 1.0e-20f);
    // X starts at DST0 and gamma at DST2. Neither the statistics nor
    // the scaled X are packed until the final BF16 rounding.
    for (uint32_t i = 0; i < vectors; ++i) {
        const vFloat x = dst_reg[0], w = dst_reg[64];
        dst_reg[0] = float32_to_bf16_rne((x * inv) * w);
        dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
