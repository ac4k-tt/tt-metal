// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "qk_queue.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "query_inputs.h"

void kernel_main() {
    constexpr uint32_t sources = get_compile_time_arg_val(0);
    const uint32_t x = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1), lane = get_arg_val<uint32_t>(2);
    auto remote = [=](uint32_t a) { return safe_get_noc_addr(x, y, a); };
    cb_wait_front(5, 1);
    auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t count = meta[0], rows = meta[1];
    // All producers, including those without work, publish their extent.
    // CB5 and CB14 have identical bases at both ends. A projection
    // worker still needs its CB2 for rotation when the weights arrive.
    constexpr uint32_t signal = 2;
    const uint32_t gate_base = get_read_ptr(2);
    noc_async_write_one_packet(get_read_ptr(5), remote(get_read_ptr(5) + 64 + 32 * lane), 32);
    if (count) {
        // The reader has zeroed the off-diagonal gate cells and posted
        // CB5. It can now continue fetching K through the independent ring.
        indexer::read_score_inputs<0, 1, 3, 3, 4, 512>(rows, meta[5], meta[6]);
        cb_wait_front(2, rows);
        noc_async_write_one_packet(get_read_ptr(2), remote(gate_base + lane * 3072), rows * 512);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(remote(get_semaphore(signal + 4)), 1);
    const auto ready = remote(get_semaphore(lane + signal));
    auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    for (uint32_t i = 0; i < count;) {
        constexpr uint32_t span = 1;
        if (i >= indexer::qk_depth)
            noc_semaphore_wait_min(credit, i + span - indexer::qk_depth);
        const uint32_t base = get_write_ptr(14) + indexer::qk_offset<sources>(i, lane);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_wait_front(4, 4 * span);
            const uint32_t src = get_read_ptr(4);
            noc_async_write_one_packet(src, remote(base + 8192 * r), 8192);
            noc_async_writes_flushed();
            cb_pop_front(4, 4 * span);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(ready, span);
        i += span;
    }
    noc_async_atomic_barrier();
}
