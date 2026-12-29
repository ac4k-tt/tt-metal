// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

#include "query_post.h"

#include "topk_rows.h"
#include "presort.h"
#include "clear_scratch.h"
#include "score_product.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0), chunks = get_compile_time_arg_val(1);
    constexpr uint32_t parts = 2;
    static_assert(cols == 4 && chunks % 2 == 0);
    constexpr uint32_t width = cols / parts, panels = chunks / parts, step = 40 / panels;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    // Within each half the 40 K tiles are consumed in their original
    // order. CB0 is immutable across both products. CB1 is published in
    // panels, so the first pair can leave before its rotary peer arrives.
    for (uint32_t part = 0; part < parts; ++part) {
        tile_regs_acquire();
        fill_zeros<width>();
        ProductPhases phases;
        phases.init<true, width, false>(0, 1, 40, true);
        for (uint32_t i = 0; i < panels; ++i) {
            if (!part)
                cb_wait_front(0, (i + 1) * step);
            cb_wait_front(1, (part * panels + i + 1) * step * width);
            for (uint32_t k = i * step; k < (i + 1) * step; ++k)
                phases.product<true, width, false>(0, 1, k, (part * 40 + k) * width, 40);
        }
        finish_projected_pair<true>(part);
    }
    static_assert(cols == 4);
    prepare_sorted_chunks();
    clear_sort_scratch<1>();
}
