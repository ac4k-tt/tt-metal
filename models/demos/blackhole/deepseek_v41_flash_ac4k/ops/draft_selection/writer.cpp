// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "maximum.hpp"

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    constexpr uint32_t count = 101, group_width = 11, group_count = (count + group_width - 1) / group_width;
    constexpr uint32_t stride = 16 * users;
    const auto w = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t rank = get_arg_val<uint32_t>(0), group = rank / group_width, local = rank % group_width;
    const uint32_t first = rank * 5;
    experimental::CB weight(2), scores(5), pairs(6);
    pairs.reserve_back(1);
    const uint32_t base = pairs.get_write_ptr();
    const uint32_t mailbox = get_write_ptr(0);
    for (uint32_t step = 0; step < 5; ++step) {
        weight.reserve_back(40);
        if (step == 0) {
            const auto dst = weight.get_write_ptr();
            for (uint32_t j = 0; j < 5; ++j) {
                noc_async_read_set_trid(j + 1);
                for (uint32_t k = 0; k < 8; ++k) {
                    noc_async_read(w.get_noc_addr(k * 505 + first + j), dst + (j * 8 + k) * 2048, 2048);
                }
            }
            for (uint32_t j = 0; j < 5; ++j) {
                noc_async_read_barrier_with_trid(j + 1);
                weight.push_back(8);
            }
            noc_async_read_set_trid(0);
        } else {
            // One entire CB revolution per step. Consumer only reads W.
            weight.push_back(40);
        }
        Winner best[users];
        for (uint32_t u = 0; u < users; ++u) {
            best[u] = {0xff800000u, 0};
        }
        // Compare low columns first. Strict comparisons preserve the
        // first index for a tie spanning the two local queues.
        scan_tiles<0, 3, users>(scores, best, first);
        cb_wait_front(12, 1);
        const auto* pair = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(12));
        for (uint32_t u = 0; u < users; ++u) {
            best[u].add(pair[2 * u], pair[2 * u + 1]);
        }
        cb_pop_front(12, 1);
        const auto publish = [&](uint32_t xy, uint32_t sem, uint32_t slot, uint32_t target) {
            const uint32_t addr = base + slot * stride;
            auto* buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
            for (uint32_t u = 0; u < users; ++u) {
                buf[4 * u] = best[u].value;
                buf[4 * u + 1] = best[u].index;
            }
            const uint32_t x = xy & 65535, y = xy >> 16;
            noc_async_write(addr, get_noc_addr(x, y, target), stride);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem)), 1);
            noc_async_atomic_barrier();
        };
        const auto merge = [&](uint32_t offset, uint32_t n, uint32_t sem) {
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
            noc_semaphore_wait_min(flag, (step + 1) * (n - 1));
            const auto* data = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + offset * stride);
            for (uint32_t i = 1; i < n; ++i) {
                for (uint32_t u = 0; u < users; ++u) {
                    const auto* q = data + 4 * (i * users + u);
                    best[u].add(q[0], q[1]);
                }
            }
        };
        if (local) {
            publish(get_arg_val<uint32_t>(1), 0, local, base + local * stride);
            continue;
        }
        merge(0, count - rank < group_width ? count - rank : group_width, 0);
        if (rank) {
            publish(get_arg_val<uint32_t>(2), 1, group_width + group, base + (group_width + group) * stride);
        } else {
            merge(group_width, group_count, 1);
            publish(get_arg_val<uint32_t>(3), 0, 0, mailbox + (step + 1) * 512);
        }
    }
}
