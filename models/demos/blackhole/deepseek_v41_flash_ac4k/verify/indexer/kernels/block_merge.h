// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sort_stream.h"
// Copy only the already stamped values. Keep the deployed segment order,
// compare direction, tie order and unfused merge of the final two lists.
inline void pick_sorted_blocks(uint32_t count) {
    constexpr uint32_t offset = 0;
    for (uint32_t i = offset; i < count; ++i) {
        const uint32_t base = i < 32 ? 0 : 4;
        const bool first = (i & 31) == 0;
        const bool last = (i & 31) == 31 || i + 1 == count;
        const uint32_t slot = base + (first ? 0 : 2);
        cb_wait_front(22, 2);
        prepare_page_copy<false, 22>(i - offset);
        copy_tile(22, 0, slot);
        copy_tile(22, 1, slot + 1);
        cb_pop_front(22, 2);
        if (!first || last) {
            prepare_page_merge<false, 2048>(i & 31);
            if (!first)
                topk_xl_merge<2048, true>(base);
            // The final merge already selected all 2048 survivors. Only a
            // future merge needs a rebuilt run, including the cross-segment
            // merge when the total exceeds 32 pages.
            if (count > 32 || !last)
                topk_xl_rebuild<2048, true>(base, last && base != 0);
        }
        if (last) {
            topk_xl_separate_indices_row_major_global_init();
            topk_xl_separate_indices_row_major_global_base<2048>(base, i < 32 ? 0 : 65536);
            if (base) {
                topk_xl_init<2048, false>();
                topk_xl_merge<2048, false>(0);
            }
        }
    }
}
