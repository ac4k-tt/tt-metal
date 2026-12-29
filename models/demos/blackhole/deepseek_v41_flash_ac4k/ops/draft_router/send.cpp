// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t out = get_compile_time_arg_val(0);
    const uint32_t xy = get_arg_val<uint32_t>(0), slot = get_arg_val<uint32_t>(1);
    auto addr = [&](uint32_t p) { return get_noc_addr(xy & 65535, xy >> 16, p); };
    cb_reserve_back(10, 160);
    for (uint32_t i = 0; i < 20; ++i) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i % 5)), 1 + i / 5);
        cb_push_back(10, 8);
    }
    cb_wait_front(out, 1);
    const uint32_t src = get_read_ptr(out);
    if constexpr (out == 14) {
        noc_async_write(src, addr(src), 4096);
    } else {
        noc_async_write(src, addr(get_write_ptr(slot)), 2048);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(addr(get_semaphore(0)), 1);
    noc_async_atomic_barrier();
}
