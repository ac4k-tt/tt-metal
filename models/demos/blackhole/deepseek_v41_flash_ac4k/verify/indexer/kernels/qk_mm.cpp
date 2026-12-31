// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

#include "clear_scratch.h"
#include "score_product.h"
#include "key_pairs.h"

void kernel_main() {
    constexpr uint32_t q = 0, k = 1, out = 4, group = 4;
    compute_kernel_hw_startup<SrcOrder::Reverse>(q, k, out);
    clear_accumulators<group>();
    cb_wait_front(5, 1);
    const uint32_t blocks = ckernel::read_tile_value(5, 0, 0);
    const uint32_t rows = ckernel::read_tile_value(5, 0, 1);
    if (!blocks)
        return;
    ProductPhases phases;
    phases.init<true, group>(q, k, 4, true);
    pack_relu_config(ReluConfig::zero());
    for (uint32_t i = 0; i < blocks;) {
        constexpr uint32_t parts = 1, span = 1;
        cb_wait_front(k, 4 * group * span);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t part = 0; part < parts; ++part) {
                if (!i && !part) {
                    cb_wait_front(q, r ? (r + 1) * 4 : 2);
                }
                tile_regs_acquire();
                for (uint32_t d = 0; d < 4; ++d) {
                    // Hold the partial sum in DST until both rotary tiles arrive.
                    if (!i && !part && !r && d == 2)
                        cb_wait_front(q, 4);
                    const uint32_t offset = group * d;
                    phases.product<true, group>(q, k, 4 * r + d, offset, 4);
                }
                tile_regs_commit();
                if (!part)
                    cb_reserve_back(out, parts * group);
                tile_regs_wait();
                for (uint32_t j = 0; j < group; ++j) {
                    // Write alternating columns into adjacent rows. Do not
                    // publish either row until both parities are in CB4.
                    pack_tile<true>(j, out, indexer::KeyPairs::row_slot(parts == 2, part, j));
                }
                tile_regs_release();
            }
            cb_push_back(out, parts * group);
        }
        i += parts;
        if (span != 4 || !(i & 2))
            cb_pop_front(k, 4 * group * span);
    }
}
