// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t ranks = get_compile_time_arg_val(2);
    constexpr auto xs = TensorAccessorArgs<3>();
    constexpr auto rs = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto ys = TensorAccessorArgs<rs.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(ys, get_common_arg_val<uint32_t>(2), ranks ? 10240u : 4096u);
    for (uint32_t i = get_arg_val<uint32_t>(0); i < rows * 5; i += cores) {
        cb_wait_front(16, 1);
        if constexpr (ranks) {
            noc_async_write(get_read_ptr(16), out.get_noc_addr(i / 5, (i % 5) * 2048), 2048);
        } else {
            noc_async_write_tile(i, out, get_read_ptr(16));
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}
