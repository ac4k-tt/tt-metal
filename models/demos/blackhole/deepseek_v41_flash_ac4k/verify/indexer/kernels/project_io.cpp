// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

#include "query_scatter.h"
#include "phase_pairs.h"

#include "presort_io.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0), panels = get_compile_time_arg_val(1);
    constexpr uint32_t chunks = panels > 10 ? 10 : panels;
    constexpr uint32_t step = 40 / chunks;
    constexpr auto qr_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    const auto qr = TensorAccessor(qr_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), 2048);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    cb_reserve_back(0, 40);
    const uint32_t base = get_write_ptr(0);
    auto announce = [&](uint32_t i) { cb_push_back(0, step); };
    // One reader serves a spatial group. Its semaphore is local to
    // projection workers and does not alias the TP8 link-ready flags.
    if (!get_arg_val<uint32_t>(3)) {
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        for (uint32_t i = 0; i < chunks; ++i) {
            noc_semaphore_wait_min(ready, i + 1);
            announce(i);
        }
    } else {
        auto issue = [&](uint32_t i) {
            noc_async_read_set_trid(i + 1);
            for (uint32_t j = 0; j < step; ++j) {
                const uint32_t k = i * step + (worker + j) % step;
                noc_async_read_one_packet(qr.get_noc_addr(k), base + 2048 * k, 2048);
            }
        };
        constexpr uint32_t window = chunks;
        for (uint32_t i = 0; i < window; ++i) issue(i);
        for (uint32_t i = 0; i < chunks; ++i) {
            noc_async_read_barrier_with_trid(i + 1);
            announce(i);
            if (i + window < chunks)
                issue(i + window);
            // The matmul may consume the local panel while we publish it.
            // CB0 is immutable until the last projection multiply completes.
            const uint32_t addr = base + i * step * 2048;
            const uint32_t targets = get_arg_val<uint32_t>(8);
            if (targets) {
                auto target_at = [&](uint32_t l1) {
                    return get_noc_multicast_addr(
                        get_arg_val<uint32_t>(4),
                        get_arg_val<uint32_t>(5),
                        get_arg_val<uint32_t>(6),
                        get_arg_val<uint32_t>(7),
                        l1);
                };
                // The sender is one of the workers in the rectangle. Its
                // own CB0 already holds the packet and is excluded from
                // targets. The local product may already use this panel.
                noc_async_write_multicast(addr, target_at(addr), step * 2048, targets);
                // Never hold back the data. Only group the notifications.
                // A receiver accepts any prefix >= its current CB wait.
                static_assert((QR_PUBLISH >> (chunks - 1)) == 1);
                if (!(QR_PUBLISH & (1u << i)))
                    continue;
                // Retire the whole prefix and the *previous* notification
                // before reusing its single L1 source word.
                noc_async_write_barrier();
                auto ready = get_semaphore(2);
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), i + 1);
                noc_semaphore_set_multicast(ready, target_at(ready), targets);
                // The next publication fences earlier writes. The last
                // notification must complete here, before reusing CB0.
                if (i + 1 == chunks)
                    noc_async_write_barrier();
            }
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
        noc_async_atomic_barrier();
    }
    constexpr auto swap_arg = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto phase_arg = TensorAccessorArgs<swap_arg.next_compile_time_args_offset()>();
    constexpr uint32_t extra = 0;
    const uint32_t rows = get_common_arg_val<uint32_t>(5);
    // CB2 has four published tiles and 4096 bytes of private scratch.
    const auto control = TensorAccessor(swap_arg, get_common_arg_val<uint32_t>(3), 32);
    const auto phase = TensorAccessor(phase_arg, get_common_arg_val<uint32_t>(4), 128);
    const uint32_t scratch = get_write_ptr(2) + 4 * 2048;
    for (uint32_t u = 0; u < rows / 6; ++u) noc_async_read_one_packet(control.get_noc_addr(u), scratch + 64 * u, 32);
    for (uint32_t row = 0; row < rows; ++row)
        noc_async_read_one_packet(phase.get_noc_addr(row), scratch + 256 + row * 128, 128);
    noc_async_read_barrier();
    using Ptr = volatile tt_l1_ptr uint32_t*;
    indexer_expand_pairs(
        reinterpret_cast<Ptr>(get_write_ptr(2)),
        reinterpret_cast<Ptr>(scratch + 256),
        reinterpret_cast<Ptr>(scratch),
        rows);
    cb_push_back(2, 4 + extra);
    // No raw projection in L1. Time the first two published columns.
    cb_wait_front(17, 2);
    scatter_query<0>(out, rows, worker);
    noc_async_write_barrier();
    constexpr uint32_t finished = 1;
    noc_semaphore_inc(
        safe_get_noc_addr(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_semaphore(0)), finished);
    noc_async_atomic_barrier();
    send_sorted();
}
