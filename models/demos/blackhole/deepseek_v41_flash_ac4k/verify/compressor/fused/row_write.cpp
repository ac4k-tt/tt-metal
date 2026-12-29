// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

void kernel_main() {
    constexpr auto za = TensorAccessorArgs<0>();
    constexpr auto la = TensorAccessorArgs<za.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const auto z = TensorAccessor(za, get_common_arg_val<uint32_t>(0), 2048);
    const auto latent = TensorAccessor(la, get_common_arg_val<uint32_t>(1), 2048);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), 32);
    const uint32_t x = get_common_arg_val<uint32_t>(3), y = get_common_arg_val<uint32_t>(4);
    const uint32_t t = get_arg_val<uint32_t>(0), offset = cp::face(t);
    if (!cp::active()) {
        return;
    }
    // The row reader consumes this slot before appending the BFP8 key to both slabs.
    const uint32_t tmp = get_write_ptr(0) + 15360;
    noc_async_read(ctrl.get_noc_addr(t / 6), tmp, 32);
    noc_async_read_barrier();
    noc_semaphore_set(cp::sem(6), 1);
    cb_wait_front(2, 1);
    const uint32_t src = get_read_ptr(2);
    noc_semaphore_set(cp::sem(0), src);
    // NoC0 writes z[0:256]. Stagger the other half by row on NoC1.
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t i = 8 + (j + t) % 8;
        cp::pair(src + i * 64, z.get_noc_addr(i) + offset);
    }
    noc_async_write_barrier();
    cp::signal_async(x, y, 2);
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t rotated = src + i * 64 + (i >= 14 ? 128 : 0);
        cp::pair(rotated, latent.get_noc_addr(i) + offset);
    }
    noc_async_write_barrier();
    // No external consumer reads the unpacked key. Drain its CB page;
    // the packed key used by Indexer is produced independently in CB5.
    cb_pop_front(2, 1);
    cb_wait_front(2, 1);
    cb_pop_front(2, 1);
    noc_async_atomic_barrier();
}
