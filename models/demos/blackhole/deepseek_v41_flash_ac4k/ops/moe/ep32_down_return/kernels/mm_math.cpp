// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t weights = 0, input = 1, meta = 2, out = 19;
    constexpr uint32_t width = 8, k = 72, lanes = ROW_LANES;
    static_assert(DST_ACCUM_MODE);
    compute_kernel_hw_startup<SrcOrder::Reverse>(input, weights, out);
    matmul_block_init<true>(input, weights, 0, width, 1, k);
    pack_untilize_dest_init<width, width>(out);
    const uint32_t lane = get_arg_val<uint32_t>(0);
    uint32_t epochs = 1;
    constexpr uint32_t experts = EP32_EXPERTS;
    uint32_t resident = experts;
    if constexpr (!DENSE_EXPERTS) {
        cb_wait_front(meta, MAX_EPOCHS);
        epochs = read_tile_value(meta, 0, 0);
    }
    for (uint32_t g = 0; g < epochs; g++) {
        if constexpr (DENSE_EXPERTS) {
            cb_wait_front(meta, 1);
            epochs = read_tile_value(meta, 0, 0);
        }
        uint32_t start = 0;
        for (uint32_t e = 0; e < experts; e++) {
            const uint32_t end = read_tile_value(meta, 0, (DENSE_EXPERTS ? 0 : 32 * g) + 4 + e);
            if (start == end) {
                continue;
            }
            // Dense epochs alternate traversal direction. Match the
            // producer's panel lifetime, including empty experts.
            const uint32_t expert = DENSE_EXPERTS && (g & 1) ? experts - 1 - e : e;
            if (!DENSE_EXPERTS || resident != expert) {
                if (DENSE_EXPERTS && resident != experts) {
                    cb_pop_front(weights, k * width);
                }
                cb_wait_front(weights, k * width);
                resident = expert;
            }
            for (uint32_t i = start + (lane + lanes - start % lanes) % lanes; i < end; i += lanes) {
                cb_wait_front(input, k);
                cb_reserve_back(out, width);
                tile_regs_acquire();
                matmul_block_k<true>(input, weights, 0, 0, 0, 0, width, 1, k, k, width);
                cb_pop_front(input, k);
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<width, width>(out, 1, 0);
                tile_regs_release();
                cb_push_back(out, width);
            }
            if constexpr (!DENSE_EXPERTS) {
                cb_pop_front(weights, k * width);
            }
            start = end;
        }
        if constexpr (DENSE_EXPERTS) {
            cb_pop_front(meta, 1);
        }
    }
    if (DENSE_EXPERTS && resident != experts) {
        cb_pop_front(weights, k * width);
    }
    pack_untilize_uninit(out);
}
