// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t page = get_compile_time_arg_val(2);
    constexpr auto xs = TensorAccessorArgs<3>();
    constexpr auto ys = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), page);
    const auto dst = TensorAccessor(ys, get_common_arg_val<uint32_t>(1), 64u);
    const uint32_t buf = get_write_ptr(SIDE);
    const uint32_t start = SIDE * cores + get_arg_val<uint32_t>(0);
    for (uint32_t r = start; r < rows; r += 2 * cores) {
        noc_async_read<64>(src.get_noc_addr(r), buf + 64 * (r / (2 * cores)), 64);
    }
    noc_async_read_barrier();
    for (uint32_t r = start; r < rows; r += 2 * cores) {
        noc_async_write_page(r, dst, buf + 64 * (r / (2 * cores)));
    }
    noc_async_write_barrier();
}
