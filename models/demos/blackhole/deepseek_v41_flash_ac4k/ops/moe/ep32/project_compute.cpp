// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/clamped_silu_glu.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"
#include "project.hpp"

void kernel_main() {
    using namespace project;
    static_assert(DST_ACCUM_MODE);
    compute_kernel_hw_startup<SrcOrder::Reverse>(a, b, out);
    if constexpr (!down) {
        clamped_silu_glu_tile_init();
    }
    matmul_block_init<true>(a, b, 0, ct, 1, k);
    if constexpr (rm) {
        pack_untilize_dest_init<ct, ct>(out);
    }
    const uint32_t lane = get_arg_val<uint32_t>(0);
    cb_wait_front(meta, 1);
    uint32_t start = 0;
    for (uint32_t e = 0; e < experts; e++) {
        const uint32_t end = read_tile_value(meta, 0, e + 1);
        const uint32_t first = first_row(start, lane);
        const bool empty = skip(start, end, first);
        start = end;
        if (empty) {
            continue;
        }
        // A complete K panel stays here until the last row for this expert.
        cb_wait_front(b, panel);
        if constexpr (!down) {
            cb_wait_front(other, panel);
        }
        for (uint32_t r = first; r < end; r += lanes) {
            cb_wait_front(a, k);
            cb_reserve_back(out, ct);
            tile_regs_acquire();
            matmul_block_k<true>(a, b, 0, 0, 0, 0, ct, 1, k, k, ct);
            if constexpr (!down) {
                matmul_block_k<true>(a, other, 0, 0, ct, 0, ct, 1, k, k, ct);
                for (uint32_t i = 0; i < ct; i++) {
                    clamped_silu_glu_tile(i, ct + i, i);
                }
            }
            cb_pop_front(a, k);
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (rm) {
                pack_untilize_dest<ct, ct>(out, 1, 0);
            } else {
                for (uint32_t i = 0; i < ct; i++) {
                    pack_tile(i, out);
                }
            }
            tile_regs_release();
            cb_push_back(out, ct);
        }
        cb_pop_front(b, panel);
        if constexpr (!down) {
            cb_pop_front(other, panel);
        }
    }
    if constexpr (rm) {
        pack_untilize_uninit(out);
    }
}
