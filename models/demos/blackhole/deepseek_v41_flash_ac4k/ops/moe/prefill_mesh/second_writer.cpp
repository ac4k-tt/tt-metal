// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t width = m == 1 ? 4 : 1, lanes = m == 1 ? 40 : 8, y = 13;
    const auto out = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(0), 4096u);
    const uint32_t lane = get_arg_val<uint32_t>(0);
    for (uint32_t col = lane * width; col < 160; col += lanes * width) {
        cb_wait_front(y, m * width);
        for (uint32_t i = 0; i < m * width; ++i) {
            const uint32_t tile = (i / width) * 160 + col + i % width;
            noc_async_write(get_read_ptr(y) + i * 4096, out.get_noc_addr(tile), 4096);
        }
        noc_async_writes_flushed();
        cb_pop_front(y, m * width);
    }
    noc_async_write_barrier();
}
