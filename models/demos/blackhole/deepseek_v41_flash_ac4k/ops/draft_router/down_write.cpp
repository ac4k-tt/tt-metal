// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t bytes = get_tile_size(20);
    static_assert(bytes == 512 || bytes == 2048);
    const uint32_t id = get_arg_val<uint32_t>(0);
    const auto out = TensorAccessor(TensorAccessorArgs<0>(), get_common_arg_val<uint32_t>(0), 2048);
    cb_wait_front(20, 4);
    const uint32_t src = get_read_ptr(20);
    for (uint32_t i = 0; i < 4; ++i) {
        const auto dst = out.get_noc_addr(i * 40 + id);
        if constexpr (bytes == 512) {
            // Restore the two leading faces to the standard physical tile.
            noc_async_write_one_packet(src + bytes * i, dst, 256);
            noc_async_write_one_packet(src + bytes * i + 256, dst + 512, 256);
        } else {
            noc_async_write(src + bytes * i, dst, bytes);
        }
    }
    noc_async_write_barrier();
}
