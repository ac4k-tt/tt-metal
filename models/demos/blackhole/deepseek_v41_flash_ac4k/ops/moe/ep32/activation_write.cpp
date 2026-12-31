// SPDX-License-Identifier: Apache-2.0
#include "activation_tiles.hpp"
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t units = get_compile_time_arg_val(1) * 5 / 32;
    constexpr auto xs = TensorAccessorArgs<2>();
    constexpr auto ms = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto os = TensorAccessorArgs<ms.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(os, get_common_arg_val<uint32_t>(2), 5504u);
    const uint32_t buf = get_write_ptr(2);
    for (uint32_t j = get_arg_val<uint32_t>(0); j < units; j += cores) {
        cb_wait_front(16, 32);
        transpose_bytes<false>(get_read_ptr(16), buf);
        cb_pop_front(16, 32);
        if (j % 5 == 0) {
            cb_wait_front(1, 32);
            const uint32_t tags = get_read_ptr(1);
            for (uint32_t r = 0; r < 32; r++) {
                noc_async_write<64>(tags + 64 * r, out.get_noc_addr(j / 5 * 32 + r), 64);
            }
        }
        for (uint32_t r = 0; r < 32; r++) {
            noc_async_write<1088>(buf + r * 1088, out.get_noc_addr(j / 5 * 32 + r, 64 + (j % 5) * 1088), 1088);
        }
        noc_async_write_barrier();
        if (j % 5 == 0) {
            cb_pop_front(1, 32);
        }
    }
}
