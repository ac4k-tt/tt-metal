// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto count_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto token_args = TensorAccessorArgs<count_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(3), 1088u);
    cb_wait_front(15, 1);
    const uint32_t strips = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(15)) * 10;
    for (uint32_t j = get_arg_val<uint32_t>(0); j < strips; j += cores) {
        cb_wait_front(16, 16);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t k = 0; k < 16; ++k) {
            noc_async_write_tile(j * 16 + k, out, src + k * 1088);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 16);
    }
}
