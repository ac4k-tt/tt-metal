// SPDX-License-Identifier: Apache-2.0
// A worker handles five adjacent vocabulary tiles for all five positions.
// Stage the next position's logits while the chip winners are exchanged.
#include "api/dataflow/dataflow_api.h"
#include "maximum.hpp"

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    const auto logits = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(0), 16160 * 4);
    const uint32_t first = get_arg_val<uint32_t>(0) * 5;
    const uint32_t source = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    Noc noc;
    experimental::CB x(1), lg(3);
    for (uint32_t step = 0; step < 5; ++step) {
        x.reserve_back(8);
        lg.reserve_back(5);
        if (!step) {
            noc.async_write_zeros(x, 8 * 2048, {.offset_bytes = 0});
            noc.async_write_zeros(lg, 5 * 4096, {.offset_bytes = 0});
            noc.write_zeros_l1_barrier();
        }
        const uint32_t base = lg.get_write_ptr();
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t u = 0; u < users; ++u) {
                const auto src = logits.get_noc_addr(step * users + u) + (first + n) * 128;
                const uint32_t target = base + n * 4096 + u * 64;
                noc_async_read(src, target, 64);
                noc_async_read(src + 64, target + 1024, 64);
            }
        }
        noc_async_read_barrier();
        lg.push_back(5);
        noc_semaphore_wait_min(ready, step + 1);
        // The coordinator publishes canonical BF16 pairs after both faces
        // have been fetched. The next step cannot start before all votes.
        const auto* rows = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(source);
        auto* tiled = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.get_write_ptr());
        for (uint32_t k = 0; k < 8; ++k) {
            for (uint32_t u = 0; u < users; ++u) {
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t dst = k * 512 + u * 8 + i;
                    const uint32_t src = u * 128 + k * 16 + i;
                    tiled[dst] = rows[src];
                    tiled[dst + 128] = rows[src + 8];
                }
            }
        }
        x.push_back(8);
        // After feeding the dot products, scan the last two columns
        // concurrently with the writer. One producer and consumer per CB.
        Winner best[users];
        for (uint32_t u = 0; u < users; ++u) {
            best[u] = {0xff800000u, 0};
        }
        experimental::CB tail(4);
        scan_tiles<3, 5, users>(tail, best, first);
        cb_reserve_back(12, 1);
        auto* pair = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(12));
        for (uint32_t u = 0; u < users; ++u) {
            pair[2 * u] = best[u].value;
            pair[2 * u + 1] = best[u].index;
        }
        cb_push_back(12, 1);
    }
}
