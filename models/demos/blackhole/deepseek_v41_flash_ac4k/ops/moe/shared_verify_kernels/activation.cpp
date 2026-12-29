// SPDX-License-Identifier: Apache-2.0
// Fetch X from the 32 FFN readout stripes while the peer RISC fetches
// Gate/Up weights. Each 32-page group becomes visible in K order.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t pages = 160, block = 32, depth = 3, bytes = 512;
    static_assert(get_tile_size(10) == bytes && get_tile_size(13) == bytes);
    const uint32_t xy = get_arg_val<uint32_t>(0), slot = get_arg_val<uint32_t>(1);
    const uint32_t index = get_arg_val<uint32_t>(2);
    const auto h = TensorAccessor(TensorAccessorArgs<0>(), get_common_arg_val<uint32_t>(0), 2048);
    cb_reserve_back(10, pages);
    const uint32_t base = get_write_ptr(10);
    for (uint32_t step = 0; step < pages / block + depth; ++step) {
        const uint32_t tag = 1 + step % depth;
        if (step >= depth) {
            noc_async_read_barrier_with_trid(tag);
            cb_push_back(10, block);
        }
        if (step < pages / block) {
            noc_async_read_set_trid(tag);
            for (uint32_t j = 0; j < block; ++j) {
                const uint32_t page = step * block + (j + index) % block;
                const auto src = h.get_noc_addr(page);
                noc_async_read_one_packet(src, base + page * bytes, 256);
                noc_async_read_one_packet(src + 512, base + page * bytes + 256, 256);
            }
        }
    }
    noc_async_read_set_trid(0);

    // Each activation worker waits for both of its original BF16 inputs.
    cb_wait_front(13, 1);
    const uint32_t gx = xy & 65535, gy = xy >> 16;
    noc_async_write(get_read_ptr(13), get_noc_addr(gx, gy, get_write_ptr(slot)), bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(gx, gy, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
}
