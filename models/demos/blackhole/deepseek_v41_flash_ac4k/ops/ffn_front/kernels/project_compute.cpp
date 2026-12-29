// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Adapted from mhc_proj5_compute. Preserve FP32 tile boundaries and
// accumulation order. Compute two quads at once, retaining the source
// order for each of the two independent groups of partial sums.
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "slots.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/identity.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
namespace ckernel::sfpu {
// Rebuild stream 3 in the fourth DST tile. Clear the spare columns
// in all four destinations before the selector adds the squared norm
// at column 24. The four tail permutations are identical.
inline void unpack_projection() {
    const sfpi::vFloat zero = 0.0f;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t f = 16 * (j / 4) + 2 * (j % 4);
        const sfpi::vFloat a = sfpi::dst_reg[f + 8];
        const sfpi::vFloat b = sfpi::dst_reg[32 + f + 8];
        const sfpi::vFloat c = sfpi::dst_reg[64 + f + 8];
        sfpi::dst_reg[96 + f] = a;
        sfpi::dst_reg[96 + f + 1] = b;
        sfpi::dst_reg[96 + f + 9] = c;
        sfpi::dst_reg[f + 8] = zero;
        sfpi::dst_reg[32 + f + 8] = zero;
        sfpi::dst_reg[64 + f + 8] = zero;
        sfpi::dst_reg[96 + f + 8] = zero;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
#ifdef FFN_FULL_ROWS
    constexpr uint32_t matrices = 4;
#else
    constexpr uint32_t matrices = 3;
#endif
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr uint32_t x = 10, w = 11, ones = 12, sel = 13, sq = 14, zq = 15, p = 17;
    compute_kernel_hw_startup(x, w, p);
    DeviceZoneScopedN("PC_ALL");
    // unpack_projection is the first SFPU op. Establish its own SFPU
    // configuration before the reads arrive, including after an SDPA sender.
    identity_tile_init();
    cb_wait_front(18, 1);
    const uint32_t valid = ckernel::read_tile_value(18, 0, 0);
    const uint32_t groups = blocks - four_rows(valid);
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t first = g * 4;
        cb_wait_front(x, first + 4);
        // X^2 is independent of the weight transfer. Four FP32 tiles fit
        // in one half of DEST. Publish the entire group in a single push.
        reconfig_data_format(x, x);
        mul_init(x, x);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_tiles(x, x, first + j, first + j, j);
        }
        tile_regs_commit();
        cb_reserve_back(sq, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) pack_tile(j, sq);
        tile_regs_release();
        cb_push_back(sq, 4);

        reconfig_data_format(x, w);
        matmul_init(x, w);
        cb_reserve_back(zq, 5);
        if (!g)
            cb_wait_front(w, 4 * matrices);
        tile_regs_acquire();
        for (uint32_t s = 0; s < matrices; ++s) {
            for (uint32_t j = 0; j < 4; ++j) matmul_tiles(x, w, first + j, 4 * s + j, s);
        }
#ifndef FFN_FULL_ROWS
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::unpack_projection, 0, VectorMode::None)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < 4; ++s) pack_tile(s, zq);
        tile_regs_release();

        // Append Q in page 4 of the same CB as the four Z_i. The final
        // five products can then use a single matmul configuration.
        if (!g)
            cb_wait_front(ones, 1);
        cb_wait_front(sq, 4);
        reconfig_data_format(sq, ones);
        matmul_init(sq, ones);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            matmul_tiles(sq, ones, j, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, zq);
        tile_regs_release();
        cb_push_back(zq, 5);
        cb_pop_front(sq, 4);

        if (!g)
            cb_wait_front(sel, 5);
        cb_wait_front(zq, 5);
        reconfig_data_format(sel, zq);
        matmul_init(sel, zq);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 5; ++i) {
            matmul_tiles(sel, zq, i, i, 0);
        }
        tile_regs_commit();
        cb_reserve_back(p, 1);
        tile_regs_wait();
        pack_tile(0, p);
        tile_regs_release();
        cb_push_back(p, 1);
        cb_pop_front(zq, 5);
    }
}
