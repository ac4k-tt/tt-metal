// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t ranks = get_compile_time_arg_val(2);
    constexpr auto xs = TensorAccessorArgs<3>();
    constexpr auto rs = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), ranks ? 4096u : 20480u);
    const auto mapping = TensorAccessor(rs, get_common_arg_val<uint32_t>(1), 64u);
    for (uint32_t i = get_arg_val<uint32_t>(0); i < rows * 5; i += cores) {
        if constexpr (ranks) {
            cb_reserve_back(0, ranks);
            for (uint32_t j = 0; j < ranks; j++) {
                noc_async_read_tile(j * rows * 5 + i, x, get_write_ptr(0) + 4096 * j);
            }
            noc_async_read_barrier();
            cb_push_back(0, ranks);
        } else {
            cb_reserve_back(1, 1);
            const uint32_t a = get_write_ptr(1);
            auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
            noc_async_read_page(i / 5, mapping, a);
            noc_async_read_barrier();
            const uint32_t n = record[0];
            cb_reserve_back(0, 6);
            const uint32_t dest = get_write_ptr(0);
            if (!n) {
                for (uint32_t o = 0; o < 4096; o += MEM_ZEROS_SIZE) {
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dest + o, MEM_ZEROS_SIZE);
                }
            }
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read(x.get_noc_addr(record[j + 1], (i % 5) * 4096), dest + j * 4096, 4096);
            }
            noc_async_read_barrier();
            cb_push_back(1, 1);
            cb_push_back(0, 6);
        }
    }
}
