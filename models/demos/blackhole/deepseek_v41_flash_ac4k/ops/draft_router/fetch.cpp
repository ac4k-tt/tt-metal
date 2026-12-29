// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0), stride = get_compile_time_arg_val(1),
                       bytes = get_compile_time_arg_val(2);
    const auto w = TensorAccessor(TensorAccessorArgs<3>(), get_common_arg_val<uint32_t>(0), bytes);
    const uint32_t column = get_arg_val<uint32_t>(0);
    cb_reserve_back(cb, 160);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t k = 0; k < 160; k += 8) {
        const uint32_t tag = 1 + (k / 8) % 6;
        if (k >= 48) {
            noc_async_read_barrier_with_trid(tag);
            cb_push_back(cb, 8);
        }
        noc_async_read_set_trid(tag);
        for (uint32_t j = k; j < k + 8; ++j) {
            noc_async_read_one_packet(w.get_noc_addr(j * stride + column), base + j * bytes, bytes);
        }
    }
    for (uint32_t i = 14; i < 20; ++i) {
        noc_async_read_barrier_with_trid(1 + i % 6);
        cb_push_back(cb, 8);
    }
    noc_async_read_set_trid(0);
}
