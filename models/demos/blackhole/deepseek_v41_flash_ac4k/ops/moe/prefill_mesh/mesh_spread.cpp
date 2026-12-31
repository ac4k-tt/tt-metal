// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// On the short lane only 20 cores unpack packets. Split each 512 KiB
// result into four parallel shards while the routing core plans offsets.
// The next Program can spend the released space on weight read-ahead.
void kernel_main() {
    constexpr uint32_t cb = 16, rows = 64, bytes = rows * 512;
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    for (uint32_t group = 0; group < 4; ++group) {
        const uint32_t xy = get_arg_val<uint32_t>(group);
        for (uint32_t part = 0; part < 4; ++part) {
            cb_wait_front(cb, rows);
            noc_async_write(get_read_ptr(cb), get_noc_addr(xy & 255, xy >> 8, base + part * bytes), bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb, rows);
        }
    }
    noc_async_write_barrier();
}
