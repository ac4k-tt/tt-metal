// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto count_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto token_args = TensorAccessorArgs<count_args.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), 10240u);
    const auto counts = TensorAccessor(count_args, get_common_arg_val<uint32_t>(1), 64u);
    const auto indices = TensorAccessor(token_args, get_common_arg_val<uint32_t>(2), 128u);
    cb_reserve_back(15, 1);
    const uint32_t meta = get_write_ptr(15);
    noc_async_read_page(0, counts, meta);
    noc_async_read_barrier();
    const uint32_t strips = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta) * 10;
    cb_push_back(15, 1);
    const uint32_t ids = get_write_ptr(14);
    for (uint32_t j = get_arg_val<uint32_t>(0); j < strips; j += cores) {
        noc_async_read_page(j / 10, indices, ids);
        cb_reserve_back(0, 16);
        const uint32_t dst = get_write_ptr(0);
        noc_async_read_barrier();
        const auto* index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t t = index[r];
            noc_async_read(source.get_noc_addr(t, (j % 10) * 1024), dst + r * 1024, 1024);
        }
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }
}
