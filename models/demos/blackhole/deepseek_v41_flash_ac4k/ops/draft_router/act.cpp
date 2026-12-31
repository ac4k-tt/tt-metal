// SPDX-License-Identifier: Apache-2.0
#include "multicast.h"

void kernel_main() {
    constexpr uint32_t bytes = get_tile_size(3);
    static_assert(bytes == get_tile_size(2));
    const uint32_t col = get_arg_val<uint32_t>(0);
    cb_wait_front(3, 1);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_write_one_packet(
            get_read_ptr(3), destination((i + 5 * col) % count, get_write_ptr(2) + bytes * col), bytes);
    }
    ready_for_consumers(col);
}
