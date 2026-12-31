// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto table = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 10240);
    cb_reserve_back(2, 1);
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    for (uint32_t i = 0; i < 1024; ++i) ones[i] = 0x3f800000;
    cb_push_back(2, 1);
    for (uint32_t g = get_arg_val<uint32_t>(0); g < get_arg_val<uint32_t>(1); ++g) {
        cb_reserve_back(20, 160);
        const auto dst = get_write_ptr(20);
        for (uint32_t t = 0; t < 32; ++t) {
            noc_async_read(table.get_noc_addr(g * 32 + t), dst + t * 10240, 10240);
        }
        noc_async_read_barrier();
        cb_push_back(20, 160);
    }
}
