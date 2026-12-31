// SPDX-License-Identifier: Apache-2.0
#include "broadcast.hpp"
using namespace tp_weights;

void kernel_main() {
    constexpr auto spec = TensorAccessorArgs<3>();
    const auto x = TensorAccessor(spec, get_common_arg_val<uint32_t>(ports + workers), tile);
    const uint32_t rank = get_arg_val<uint32_t>(0), w = get_arg_val<uint32_t>(1);
    auto local_addr = [](uint32_t id, uint32_t dst) {
        const uint32_t xy = get_common_arg_val<uint32_t>(id);
        return get_noc_addr(xy & 255, xy >> 8, dst);
    };
    for (uint32_t i = 0; i < slots * 8; ++i) {
        *ptr(base() + 32 * i) = 0;
    }
    for (uint32_t p = w, j = 0; p < pages; p += workers, ++j) {
        for (uint32_t i = 0; i < block; ++i) {
            if (p * block + i < total) {
                noc_async_read(x.get_noc_addr(p * block + i), buf(j, rank) + i * tile, tile);
            } else {
                for (uint32_t k = 0; k < tile / 4; ++k) {
                    ptr(buf(j, rank) + i * tile)[k] = 0;
                }
            }
        }
    }
    noc_async_read_barrier();
    *ptr(get_semaphore(1)) = 1;
    noc_semaphore_inc(local_addr(0, get_semaphore(0)), 1);
    // Forward one of the three second-hop arrivals on the remaining axis.
    for (uint32_t step = 0; step < 2; ++step) {
        for (uint32_t p = w, j = 0; p < pages; p += workers, ++j) {
            for (uint32_t d = 0; d < directions; ++d) {
                const uint32_t next = (d + 1) % directions;
                if (step && next != (p / 2) % directions) {
                    continue;
                }
                wait(arrived(j, source(rank, next, step + 1)));
                noc_semaphore_inc(local_addr(2 * next + p % 2, ready(step, p)), 1);
            }
        }
    }
    noc_async_atomic_barrier();
}
