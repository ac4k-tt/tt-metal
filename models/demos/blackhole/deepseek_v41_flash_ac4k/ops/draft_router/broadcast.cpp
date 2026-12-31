// SPDX-License-Identifier: Apache-2.0
// One sender owns the rectangle. Its read side prefetches alternating
// eight-tile stripes. Never reuse an activation page within this call.
#include "multicast.h"
#include "../draft_multicast.hpp"
void kernel_main() {
    const auto x = TensorAccessor(TensorAccessorArgs<0>(), get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t base = get_write_ptr(10);
    constexpr uint32_t window = 4;
    auto issue = [&](uint32_t step) {
        const uint32_t tile0 = step * 8;
        noc_async_read_set_trid(1 + step % window);
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j)
            noc_async_read_one_packet(x.get_noc_addr(tile0 + j), base + (tile0 + j) * 2048, 2048);
    };
    for (uint32_t i = 0; i < window; ++i) {
        issue(i);
    }
    for (uint32_t step = 0; step < 20; ++step) {
        noc_async_read_barrier_with_trid(1 + step % window);
        if (step + window < 20) {
            issue(step + window);
        }
        const uint32_t p = base + step * 8 * 2048;
        dspark::publish<8 * 2048>(p, p, notify(step % 5, 1 + step / 5), get_arg_val<uint32_t>(1), 2);
    }
    noc_async_read_set_trid(0);
}
