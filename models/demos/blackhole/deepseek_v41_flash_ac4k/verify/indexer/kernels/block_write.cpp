// SPDX-License-Identifier: Apache-2.0
#include "block_control.h"
#include "block_bitmap.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    const uint32_t owner = get_arg_val<uint32_t>(0);
    cb_wait_front(9, 1);
    auto* meta = reinterpret_cast<BlockMeta>(get_read_ptr(9));
    const uint32_t blocks = meta[2];
    const uint32_t base = get_write_ptr(15);
    if (blocks <= kBlockItems) {
        return;
    } else {
        cb_wait_front(17, 1);
        build_bitmap<0>(meta);
    }
    const uint32_t row = meta[3], used = bitmap_bytes(blocks);
    const uint32_t replies = get_write_ptr(8) + get_common_arg_val<uint32_t>(0),
                   flags = get_common_arg_val<uint32_t>(1);
    auto route = [&](uint32_t link, uint32_t dest) {
        return safe_get_noc_addr(get_arg_val<uint32_t>(1 + 2 * link), get_arg_val<uint32_t>(2 + 2 * link), dest);
    };
    const uint32_t first = row & 1;
    noc_async_write(base, route(first, replies + owner * bytes), used);
    noc_async_write_barrier();
    const uint32_t ready = flags + (kReplyReady + owner) * 16;
    noc_semaphore_inc(route(first, ready), 1);
    noc_async_atomic_barrier();
}
