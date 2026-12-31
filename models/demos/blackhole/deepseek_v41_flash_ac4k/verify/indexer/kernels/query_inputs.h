// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace indexer {

#ifdef WRITER_QUERY
// The BRISC can receive Q and G before becoming either the final score
// writer or a QK sender. In the latter case semaphore 2 already belongs
// to the return credits. Keep every query notification in a disjoint slot.
template <
    uint32_t common,
    uint32_t query_arg,
    uint32_t run_arg,
    uint32_t signal_base,
    uint32_t group,
    uint32_t gate_bytes>
inline void read_score_inputs(uint32_t n, uint32_t u, uint32_t lane) {
    [[maybe_unused]] constexpr uint32_t face_bytes = gate_bytes == 512 ? 256 : 512;
    constexpr auto q_arg = TensorAccessorArgs<query_arg>();
    const auto q = TensorAccessor(q_arg, get_common_arg_val<uint32_t>(common + WRITER_QUERY), 2048);
    constexpr uint32_t first_row = 0, step = 1;
#ifdef WRITER_GATE
    auto request_gate = [&]() {
#ifdef ASYNC_GATE
        // Query rows use 1..6, the key reader uses 9..12 when
        // sharing both NoCs. All earlier mask reads have retired.
        noc_async_read_set_trid(7);
#endif
        const uint32_t replica = get_common_arg_val<uint32_t>(common + WRITER_GATE);
        const uint32_t raw = replica ? replica : get_write_ptr(3);
        const uint32_t wt = get_write_ptr(2);
        constexpr uint32_t input_bytes = gate_bytes, input_face = face_bytes;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t r = 6 * u + j;
            const uint32_t a = raw + (r >> 4) * 1024 + (r & 15) * 32;
            const uint32_t b = wt + input_bytes * j + j * 32;
            noc_async_read_one_packet(get_noc_addr(a), b, 32);
            noc_async_read_one_packet(get_noc_addr(a + 512), b + input_face, 32);
        }
    };
    auto publish_gate = [&]() {
#ifdef ASYNC_GATE
        noc_async_read_barrier_with_trid(7);
#else
        noc_async_read_barrier();
#endif
        cb_push_back(2, n);
    };
#endif
#ifdef QUERY_ROWS
    const uint32_t dest = get_write_ptr(0);
#endif
#ifdef STREAM_QUERY
#ifdef WAIT_QUERY
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait_min(ready, 1);
#endif
    // Both halves use the same per-row transaction ID. For row
    // zero we may retire the unrotated pair independently.
    for (uint32_t r = first_row; r < n; r += step) {
        noc_async_read_set_trid(r + 1);
        for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t tile = 4 * r + ((lane + j) & 1);
            noc_async_read_one_packet(q.get_noc_addr(u * 24 + tile), dest + 2048 * tile, 2048);
        }
    }
#ifdef PRIME_QUERY
    if (!first_row) {
        noc_async_read_barrier_with_trid(1);
    }
    cb_push_back(0, 2);
#endif
#ifdef WAIT_QUERY
    noc_semaphore_wait_min(ready, 2);
#endif
#ifdef ASYNC_GATE
    // A value of 2 can be skipped if the final Q pair arrived first.
    // Publish G immediately when there is no Q work to overlap.
#ifdef NOTIFY_GATE_COPY
    const bool before_query = *ready == 2;
#else
    constexpr bool before_query = false;
#endif
    request_gate();
#ifdef NOTIFY_GATE_COPY
    if (before_query) {
        publish_gate();
        noc_semaphore_wait_min(ready, 3);
    }
#endif
#endif
    constexpr uint32_t first_d = 2;
#else
#ifdef WAIT_QUERY
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
#endif
    constexpr uint32_t first_d = 0;
#endif
#ifdef QUERY_ROWS
    // One read transaction per position. Retire only the four
    // 32x32 tiles used by this QK row, then let UNPACK start.
    for (uint32_t r = first_row; r < n; r += step) {
        noc_async_read_set_trid(r + 1);
        for (uint32_t j = 0; j < 4 - first_d; ++j) {
            const uint32_t tile = 4 * r + first_d + ((lane + j) & (3 - first_d));
            noc_async_read_one_packet(q.get_noc_addr(u * 24 + tile), dest + 2048 * tile, 2048);
        }
    }
    noc_async_read_set_trid(0);
#ifdef ASYNC_GATE
    if (!before_query)
        publish_gate();
#endif
#ifdef PRIME_QUERY
    constexpr uint32_t primed = 2;
#else
    constexpr uint32_t primed = 0;
#endif
    auto advance = [](uint32_t row) { cb_push_back(0, row ? 4 : 4 - primed); };
    for (uint32_t r = 0; r < n; ++r) {
        noc_async_read_barrier_with_trid(r + 1);
        advance(r);
    }
    noc_async_read_barrier();
#else
    const uint32_t first_q = lane % (n * 4);
    for (uint32_t i = 0; i < n * 4; ++i) {
        const uint32_t tile = i + first_q < n * 4 ? i + first_q : i + first_q - n * 4;
        noc_async_read_one_packet(q.get_noc_addr(u * 24 + tile), get_write_ptr(0) + 2048 * tile, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(0, n * 4);
#endif
}
#endif
}  // namespace indexer
