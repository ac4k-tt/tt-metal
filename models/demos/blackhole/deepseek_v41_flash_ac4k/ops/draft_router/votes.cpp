// SPDX-License-Identifier: Apache-2.0
#include "multicast.h"
void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(0);
    cb_wait_front(17, 1);
    cb_wait_front(18, 1);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t user = (i + 5 * col) % count;
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t offset = (user / 16) * 2048 + half * 1024 + (user % 16) * 64;
            noc_async_write_one_packet(
                get_read_ptr(17) + offset, destination(user, get_write_ptr(6) + 4096 * col + offset), 64);
            noc_async_write_one_packet(
                get_read_ptr(18) + offset, destination(user, get_write_ptr(7) + 4096 * col + offset), 64);
        }
    }
    ready_for_consumers(col);
}
