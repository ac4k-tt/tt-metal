// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 128);
    for (uint32_t g = get_arg_val<uint32_t>(0); g < get_arg_val<uint32_t>(1); ++g) {
        cb_reserve_back(6, 1);
        auto* partial = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
        // Build [token, former N rank] in tile order, fusing the old transpose.
        for (uint32_t rank = 0; rank < 32; ++rank) {
            cb_wait_front(5, 1);
            auto* dot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
            for (uint32_t t = 0; t < 32; ++t) {
                const uint32_t row = (t / 16) * 512 + (t % 16) * 16;
                partial[row + (rank / 16) * 256 + rank % 16] = dot[row];
            }
            cb_pop_front(5, 1);
        }
        cb_push_back(6, 1);
        cb_wait_front(21, 1);
        const auto addr = get_read_ptr(21);
        auto* inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t t = 0; t < 32; ++t) inv[t] = inv[(t / 16) * 512 + (t % 16) * 16];
        noc_async_write(addr, out.get_noc_addr(g), 128);
        noc_async_write_barrier();
        cb_pop_front(21, 1);
    }
}
