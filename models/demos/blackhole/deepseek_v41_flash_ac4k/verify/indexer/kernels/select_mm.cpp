// SPDX-License-Identifier: Apache-2.0
#include "topk_rows.h"
#include "merge.h"

#include "presort.h"
template <bool local>
inline void reduce_pages(uint32_t chunks) {
    if (ckernel::read_tile_value(9, 0, 1) & indexer::separate_tags)
        reduce_presorted<true, local>(chunks);
    else
        reduce_presorted<false, local>(chunks);
}

void kernel_main() {
    compute_kernel_hw_startup(25, 17);
    pack_untilize_dest_init<1, 1>(17);
    cb_wait_front(9, 1);
    const uint32_t chunks = ckernel::read_tile_value(9, 0, 0);
    if (!chunks)
        return;
    tile_regs_acquire();
#ifdef LOCAL_PRESORT
    if (!ckernel::read_tile_value(9, 0, 9))
        reduce_pages<true>(chunks);
    else
#endif
        reduce_pages<false>(chunks);
    publish_candidates<25>();
    if (!ckernel::read_tile_value(9, 0, 10))
        return;
    reconfig_data_format_srca(25, 11);
    global_positions();
    sort_addresses();
}
