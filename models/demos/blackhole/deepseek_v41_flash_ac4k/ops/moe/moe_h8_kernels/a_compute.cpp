// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "splitk_layout.h"

#include "route_loop.h"

static void run_block(const splitk::ExpertBlock& block) {
    using namespace splitk;
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    CircularBuffer x(cb_x), weights(cb_pair_weights), partial(cb_partial);
    if (block.sequence != 0) {
        reconfig_full_operand(7, 7);
        pack_reconfig_data_format(cb_partial, cb_x);
    }
    fast_tilize_init(7, k_tiles, cb_x);
    CircularBuffer raw(7);
    raw.wait_front(32);
    x.reserve_back(k_tiles);
    fast_tilize_block(7, k_tiles, cb_x);
    x.push_back(k_tiles);
    raw.pop_front(32);
    fast_tilize_uninit(7, cb_x, k_tiles);
    reconfig_full_operand<SrcOrder::Reverse>(cb_x, cb_pair_weights);
    pack_reconfig_data_format(cb_x, cb_partial);
    matmul_init(cb_x, cb_pair_weights);
#ifdef TRISC_MATH
    if (block.rows <= 8) {
        // Eight live rows use the native H8 MOP with the full-width stored tiles.
        _llk_math_matmul_init_<MATH_FIDELITY, MM_THROTTLE>(8, 32, 32, 32, true, false, 1, 1);
        throttled_mop_status = 0;
    }
#endif
    x.wait_front(k_tiles);
    for (uint32_t projection = 0; projection < 2 * columns / groups; ++projection) {
        weights.wait_front(k_tiles);
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_tiles; ++k) {
            matmul_tiles(cb_x, cb_pair_weights, k, k, 0);
        }
        tile_regs_commit();
        partial.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_partial);
        tile_regs_release();
        partial.push_back(1);
        weights.pop_front(k_tiles);
    }
        x.pop_front(k_tiles);
}

void kernel_main() {
    compute_kernel_hw_startup(7, splitk::cb_x);
    splitk::for_each_block(run_block);
}
