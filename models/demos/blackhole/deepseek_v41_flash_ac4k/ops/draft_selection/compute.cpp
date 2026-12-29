// SPDX-License-Identifier: Apache-2.0
// Keep the five small Markov products in DST until the FP32 logit add.
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t x = 1, w = 2, logits = 3, y = 5;
    compute_kernel_hw_startup<SrcOrder::Reverse>(x, w, y);
    for (uint32_t step = 0; step < 5; ++step) {
        cb_wait_front(x, 8);
        cb_wait_front(logits, 5);
        for (uint32_t j = 0; j < 5; ++j) {
            reconfig_data_format(w, x);
            matmul_init(x, w);
            cb_wait_front(w, 8);
            const uint32_t queue = j < 3 ? y : 4;
            cb_reserve_back(queue, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 8; ++k) {
                matmul_tiles(x, w, k, k, 0);
            }
            reconfig_data_format_srca(logits);
            copy_init(logits);
            copy_tile(logits, j, 1);
            add_binary_tile_init();
            add_binary_tile<ckernel::DstRoundingMode::NearestEven>(1, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, queue);
            tile_regs_release();
            cb_push_back(queue, 1);
            cb_pop_front(w, 8);
        }
        cb_pop_front(x, 8);
        cb_pop_front(logits, 5);
    }
}
