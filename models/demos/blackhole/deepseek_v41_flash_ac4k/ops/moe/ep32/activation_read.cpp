// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t units = get_compile_time_arg_val(1) * 5 / 32;
    constexpr auto xs = TensorAccessorArgs<2>();
    constexpr auto ms = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), 2048u);
    const auto m = TensorAccessor(ms, get_common_arg_val<uint32_t>(1), 64u);
    for (uint32_t j = get_arg_val<uint32_t>(0); j < units; j += cores) {
        cb_reserve_back(0, 32);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t t = 0; t < 32; t++) {
            noc_async_read<2048>(x.get_noc_addr(j * 32 + t), dst + t * 2048, 2048);
        }
        if (j % 5 == 0) {
            cb_reserve_back(1, 32);
            const uint32_t tags = get_write_ptr(1);
            for (uint32_t r = 0; r < 32; r++) {
                noc_async_read_page(j / 5 * 32 + r, m, tags + 64 * r);
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, 32);
        if (j % 5 == 0) {
            cb_push_back(1, 32);
        }
    }
}
