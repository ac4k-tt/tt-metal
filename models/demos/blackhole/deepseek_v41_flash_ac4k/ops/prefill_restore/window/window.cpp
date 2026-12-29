// SPDX-License-Identifier: Apache-2.0
#include "rows.hpp"
using namespace handoff;

void kernel_main() {
    constexpr auto src = TensorAccessorArgs<0>();
    constexpr auto dst = TensorAccessorArgs<src.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(src, get_arg_val<uint32_t>(0), row_bytes);
    const auto y = TensorAccessor(dst, get_arg_val<uint32_t>(1), row_bytes);
    const uint32_t layer = get_arg_val<uint32_t>(2);
    const uint32_t end = get_arg_val<uint32_t>(4), lo = end - window;
    const uint32_t begin = lo / rows * rows;
    const uint32_t packets = (end - begin + rows - 1) / rows;
#ifndef LOCAL_WINDOW
    const uint32_t rank = get_arg_val<uint32_t>(3), start = get_arg_val<uint32_t>(5);
    for (uint32_t j = 0; j < max_packets; ++j) {
        *word(arrived(j)) = 0;
    }
#endif
    for (uint32_t j = 0; j < packets; ++j) {
        const uint32_t first = begin + rows * j;
#ifndef LOCAL_WINDOW
        if ((first - start) / stripe != rank) {
            continue;
        }
#endif
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t p = first + i;
            if (p >= lo && p < end) {
                noc_async_read(x.get_noc_addr(p % ring), page(j) + i * row_bytes, row_bytes);
            } else {
                for (uint32_t k = 0; k < row_bytes / 4; ++k) {
                    word(page(j) + i * row_bytes)[k] = 0;
                }
            }
        }
    }
    noc_async_read_barrier();
#ifndef LOCAL_WINDOW
    noc_semaphore_inc(addr(0, get_semaphore(0)), 1);
    wait(get_semaphore(1));
#endif
    for (uint32_t j = 0; j < packets; ++j) {
        const uint32_t first = begin + j * rows;
#ifndef LOCAL_WINDOW
        const uint32_t root = (first - start) / stripe;
        if (root != rank) {
            wait(arrived(j));
        }
        const uint32_t mask = children(rank, root, layer);
        for (uint32_t d = 0; d < 4; ++d) {
            if (mask & (1u << d)) {
                noc_semaphore_inc(addr(2 * d + layer % 2, ready(layer, j)), 1);
            }
        }
#endif
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t p = first + i;
            if (p >= lo && p < end) {
                noc_async_write(page(j) + i * row_bytes, y.get_noc_addr(layer * window + p - lo), row_bytes);
            }
        }
    }
    noc_async_full_barrier();
}
