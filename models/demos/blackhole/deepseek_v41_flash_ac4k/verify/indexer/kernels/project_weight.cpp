// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

#include "query_scatter.h"

#include "presort_io.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0), chunks = get_compile_time_arg_val(1);
    constexpr uint32_t packets = get_compile_time_arg_val(2), solo = get_compile_time_arg_val(3);
    constexpr uint32_t tiles = 40 * cols, bytes = tiles * 1088, block = bytes / chunks;
    constexpr uint32_t burst = block / packets;
    static_assert(burst <= 16384 && burst % 64 == 0);
    const uint32_t bank = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1), vc = get_arg_val<uint32_t>(2);
    constexpr uint32_t streams = 1;
    const uint32_t weight = get_common_arg_val<uint32_t>(0);
    cb_reserve_back(1, tiles);
    const uint32_t dst = get_write_ptr(1);
    // Read a contiguous 5-tile group in this bank. The gate worker
    // fetches the individual tiles from L1 in their original K order.
    static_assert(cols == 4 * streams);
    const auto wg = get_noc_addr_from_bank_id<true>(bank, get_common_arg_val<uint32_t>(2) + lane * 5 * 2048);
    noc_async_read_set_trid(11);
    noc_async_read_one_packet(wg, get_write_ptr(10), 5 * 2048, noc_index, vc);
    // The model stores the WiQ matrix interleaved in K-major order.
    // At most 10 live transaction IDs. For finer K increments, retire
    // each ID before reusing it. Never wait for the next panel to publish
    // the one already consumed by the matmul.
    constexpr uint32_t window = chunks > 10 ? 10 : chunks;
    // Early gate or key atomics must not clobber the read template
    // while a later panel still depends on its bank, VC and length.
    static_assert(window == chunks || read_cmd_buf != write_at_cmd_buf);
    static_assert(window <= 10 && chunks % window == 0);
    auto issue = [&](uint32_t i) {
        noc_async_read_set_trid(i % window + 1);
        constexpr uint32_t pages = tiles / chunks;
        static_assert(cols == 4 && tiles % chunks == 0);
        const uint32_t head = lane * 8 + bank;
        for (uint32_t j = 0; j < pages; ++j) {
            // Each head computes two 64-wide projections, in two waves.
            const uint32_t page = i * pages + j;
            const uint32_t k = page / 2 % 40;
            const uint32_t col = head * 4 + page / 80 * 2 + page % 2;
            const auto src = get_noc_addr_from_bank_id<true>(col % 8, weight + (k * 16 + col / 8) * 1088);
            noc_async_read_one_packet(src, dst + page * 1088, 1088, noc_index, vc);
        }
    };
    for (uint32_t i = 0; i < window; ++i) issue(i);
    noc_async_read_barrier_with_trid(11);
    noc_semaphore_inc(safe_get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_semaphore(3)), streams);
    auto release = [&]() {
        // Semaphore 1 has a unique writer on each scorer. No gate
        // multicast in this mode. Q and G still use the original fences.
        const uint32_t n = get_arg_val<uint32_t>(5);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t dst_xy = get_arg_val<uint32_t>(6 + j);
            noc_semaphore_inc(safe_get_noc_addr(dst_xy >> 8, dst_xy & 255, get_semaphore(1)), 1);
        }
    };
    if constexpr (window == chunks)
        noc_async_read_set_trid(0);
    for (uint32_t i = 0; i < chunks; ++i) {
        noc_async_read_barrier_with_trid(i % window + 1);
        if constexpr (!solo)
            cb_push_back(1, tiles / chunks);
        // Keep words 16..19 exclusively for the first sorted arrivals.
        if constexpr (window < chunks) {
            if (i + window < chunks)
                issue(i + window);
        }
    }
    if constexpr (window < chunks)
        noc_async_read_set_trid(0);
    noc_async_read_barrier();
    release();
    noc_async_atomic_barrier();
    constexpr auto out_args = TensorAccessorArgs<5>();
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(3), 2048);
    const uint32_t rows = get_common_arg_val<uint32_t>(4);
    const uint32_t worker = lane * 8 + bank;
    scatter_query<1>(out, rows, worker);
    noc_async_write_barrier();
    noc_semaphore_inc(safe_get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_semaphore(0)), streams);
    noc_async_atomic_barrier();
    read_for_sort(lane * 8 + bank, get_compile_time_arg_val(4));
}
