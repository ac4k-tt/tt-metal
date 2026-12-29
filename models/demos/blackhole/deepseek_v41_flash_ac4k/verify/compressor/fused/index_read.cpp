// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

void kernel_main() {
    constexpr auto wa = TensorAccessorArgs<0>();
    const auto w = TensorAccessor(wa, get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t col = get_arg_val<uint32_t>(0);
    if (!cp::publish(cp::wait(7) != cp::issued))
        return;
    cb_reserve_back(3, 16);
    for (uint32_t k = 0; k < 16; ++k) {
        noc_async_read_one_packet(w.get_noc_addr(4 * k + col), get_write_ptr(3) + k * 2048, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(3, 16);
    constexpr uint32_t activation = CP_U <= 2 ? 6 : 1;
    constexpr uint32_t bytes = CP_U <= 2 ? 1024 : 2048;
    cb_reserve_back(activation, 16);
    cp::wait(3);
    constexpr auto za = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto z = TensorAccessor(za, get_common_arg_val<uint32_t>(1), 2048);
    const uint32_t dst = get_write_ptr(activation);
    for (uint32_t block = 0; block < 4; ++block) {
        noc_async_read_set_trid(block + 1);
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t j = block * 4 + ((k + col) & 3);
            noc_async_read_one_packet(z.get_noc_addr(j), dst + j * bytes, bytes);
        }
        if (block) {
            noc_async_read_barrier_with_trid(block);
            cb_push_back(activation, 4);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(activation, 4);

    cb_wait_front(2, 1);
    cp::scatter<1, true>(get_read_ptr(2), col, get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5));
    noc_async_write_barrier();
    cp::signal(get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3), 4);
}
