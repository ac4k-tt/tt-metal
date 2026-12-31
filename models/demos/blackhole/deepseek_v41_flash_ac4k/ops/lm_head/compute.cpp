// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t columns = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t n = get_compile_time_arg_val(2);
    static_assert(columns % n == 0 && block % n == 0 && (160 * n) % block == 0);
    constexpr uint32_t step = block / n;
#ifdef LM_PARTIAL
    constexpr bool l1_acc = true;
    constexpr uint32_t partial = LM_PARTIAL;
#else
    constexpr bool l1_acc = false;
    constexpr uint32_t partial = LM_LOGITS;
#endif
    constexpr uint32_t kt = l1_acc ? step : 1;
    compute_kernel_hw_startup<SrcOrder::Reverse>(LM_H, 0, partial);
    cb_wait_front(LM_GATE, 1);
    // UNPACK mailbox-distributes this decision to MATH and PACK.
    if (!ckernel::read_tile_value(LM_GATE, 0, 0)) {
        return;
    }
    matmul_block_init(LM_H, 0, 0, n, 1, kt);
    constexpr uint32_t group_tiles = 160 / LM_H_GROUPS;
    static_assert(group_tiles % (block / n) == 0);
    for (uint32_t group = 0; group < columns / n; ++group) {
        static_assert(n == 4 && columns == 8 && block == 8);
        const bool short_group = group == 1 && get_arg_val<uint32_t>(0) > 56;
        const uint32_t width = short_group ? 3 : n;
        if (short_group) {
            matmul_block_init(LM_H, 0, 0, 3, 1, kt);
        }
        cb_reserve_back(LM_LOGITS, n);
        if constexpr (!l1_acc) {
            tile_regs_acquire();
        }
        for (uint32_t k = 0; k < 160; k += step) {
            if (group == 0 && k % group_tiles == 0) {
                cb_wait_front(LM_H, k + group_tiles);
            }
            cb_wait_front(0, block);
            if constexpr (l1_acc) {
                tile_regs_acquire();
                if (k + step == 160) {
                    // Reload the accumulated FP32 partial before the last two K tiles.
                    reconfig_data_format_srca(0, partial);
                    copy_init(partial);
                    cb_wait_front(partial, n);
                    copy_block(partial, 0, 0, width);
                    cb_pop_front(partial, n);
                    reconfig_data_format_srca(partial, 0);
                    matmul_block_init(LM_H, 0, 0, width, 1, kt);
                }
            }
            for (uint32_t r = 0; r < step; ++r) {
                matmul_block(LM_H, 0, k + r, r * width, 0, false, width, 1, kt);
            }
            cb_pop_front(0, block);
            if constexpr (l1_acc) {
                if (k + step < 160) {
                    tile_regs_commit();
                    cb_reserve_back(partial, n);
                    tile_regs_wait();
                    // The four-page CB wraps to the same addresses for each K block.
                    // Overwrite on block zero and accumulate blocks 1 through 78.
                    if (k < 2 * step) {
                        pack_reconfig_l1_acc(k == step);
                    }
                    pack_block(0, partial, width);
                    tile_regs_release();
                    cb_push_back(partial, n);
                    if (k + 2 * step < 160) {
                        cb_wait_front(partial, n);
                        cb_pop_front(partial, n);
                    }
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (l1_acc) {
            pack_reconfig_data_format(LM_LOGITS);
            pack_reconfig_l1_acc(0);
        }
        for (uint32_t i = 0; i < width; ++i) {
            pack_tile(i, LM_LOGITS);
        }
        tile_regs_release();
        // Keep fixed CB slots. Writer skips the absent fourth tile.
        cb_push_back(LM_LOGITS, n);
    }
}
