// SPDX-License-Identifier: Apache-2.0
#include "block_control.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

void kernel_main() {
    const uint32_t flags = get_common_arg_val<uint32_t>(1);
    cb_wait_front(9, 1);
    auto* meta = reinterpret_cast<BlockMeta>(get_read_ptr(9));
    // CB20 on a sorter and CB22 on a picker are both first at the same
    // local address. BRISC never advances the input CB20 read pointer.
    const uint32_t output = get_read_ptr(20);
    const uint32_t count = meta[0];
    for (uint32_t i = 0; i < count; ++i) {
        // CB26 cannot become ready until the reader has published the
        // chosen input descriptor and MATH has used it.
        cb_wait_front(26, 2);
        const uint32_t work = meta[i + 1], slot = work >> 20;
        const uint32_t page = work & 63, target = (work >> 6) & 3;
        const uint32_t x = get_arg_val<uint32_t>(2 * target), y = get_arg_val<uint32_t>(2 * target + 1);
        noc_async_write(get_read_ptr(26), safe_get_noc_addr(x, y, output + page * 8192), 8192);
        noc_async_write_barrier();
        noc_semaphore_inc(safe_get_noc_addr(x, y, flags + 16 * page), 1);
        cb_pop_front(26, 2);
    }
    noc_async_atomic_barrier();
}
