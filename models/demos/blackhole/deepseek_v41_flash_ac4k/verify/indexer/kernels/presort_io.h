// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "score_layout.h"
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

using SortMeta = volatile tt_l1_ptr uint32_t*;
// On rankers offset 3 is free (it is used only by the block pickers).
constexpr uint32_t ready_sem = 5, queue_sem = 6, odd_sem = 3;
// Gate/query release multicasts reach the entire grid, including rankers.
// Reserve separate counters for lanes 2 and 3. Credits return on 6.
inline uint32_t sort_signal(uint32_t lane) { return lane == 0 ? queue_sem : (lane == 1 ? odd_sem : lane + 6); }
inline uint32_t sort_endpoint(uint32_t index) { return get_arg_val<uint32_t>(8 + index); }
inline uint64_t sort_address(uint32_t index, uint32_t addr) {
    const uint32_t xy = sort_endpoint(index);
    return safe_get_noc_addr(xy >> 8, xy & 255, addr);
}
constexpr uint32_t sort_depth = 8, sorted_bytes = 4096;

// A 32-byte row header carries the count, tail length, rank, visible count,
// ranker coordinates, raw inbox base, and the sorted-packet queue base.
// Raw L1 pages last through the entire invocation. The projection worker
// can pull them concurrently with the L20 router.
inline void read_for_sort(uint32_t head, uint32_t rows) {
    auto* meta = reinterpret_cast<SortMeta>(get_write_ptr(24));
    if (head >= rows) {
        meta[0] = 0;
        meta[2] = 0;
        meta[3] = 1;
        cb_push_back(24, 1);
        return;
    }
    auto* ready = reinterpret_cast<SortMeta>(get_semaphore(ready_sem));
    noc_semaphore_wait_min(ready, 1);
    const uint32_t count = meta[0];
    const uint32_t origin = meta[2], stride = meta[3];
    const uint32_t rx = meta[4], ry = meta[5], base = meta[6];
    cb_push_back(24, 1);
#ifdef STREAM_PRESORT
    // The projection reader has retired all previous transactions. The
    // four CB25 slots now belong to successive pages of this one source.
    // Never sleep on an unpublished page while an older read is in flight.
    constexpr uint32_t depth = 4;
    const uint32_t ring = get_write_ptr(25);
    uint32_t sent = 0, pushed = 0;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(1 + pushed % depth);
        cb_push_back(25, 1);
        ++pushed;
    };
    for (uint32_t i = origin; i < count; i += stride) {
        invalidate_l1_cache();
        while (sent != pushed &&
               (sent - pushed >= depth || *ready < sent + 2 || !cb_pages_reservable_at_back(25, sent - pushed + 1))) {
            retire();
        }
        cb_reserve_back(25, sent - pushed + 1);
        if (sent == pushed)
            noc_semaphore_wait_min(ready, sent + 2);
        noc_async_read_set_trid(1 + sent % depth);
        noc_async_read_one_packet(
            safe_get_noc_addr(rx, ry, base + i * indexer::score_stride), ring + (sent % depth) * 2048, 1024);
        ++sent;
    }
    while (sent != pushed) retire();
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
#else
    for (uint32_t i = origin; i < count; i += stride) {
        cb_reserve_back(25, 1);
        noc_semaphore_wait_min(ready, i / stride + 2);
        noc_async_read_one_packet(safe_get_noc_addr(rx, ry, base + i * indexer::score_stride), get_write_ptr(25), 1024);
        noc_async_read_barrier();
        cb_push_back(25, 1);
    }
#endif
}

inline void send_sorted() {
    cb_wait_front(24, 1);
    auto* meta = reinterpret_cast<SortMeta>(get_read_ptr(24));
    const uint32_t count = meta[0];
    const uint32_t origin = meta[2], stride = meta[3];
    if (count <= origin)
        return;
    const uint32_t rx = meta[4], ry = meta[5], base = meta[7];
    auto* credit = reinterpret_cast<SortMeta>(get_semaphore(queue_sem));
    const auto ready = safe_get_noc_addr(rx, ry, get_semaphore(sort_signal(origin)));
    for (uint32_t i = origin; i < count; i += stride) {
        cb_wait_front(26, 1);
        if (i >= sort_depth)
            noc_semaphore_wait_min(credit, (i - sort_depth) / stride + 1);
        const uint32_t offset = (i % sort_depth) * sorted_bytes;
        // Only the first two faces contain score and stamp words.
        noc_async_write_one_packet(get_read_ptr(26), safe_get_noc_addr(rx, ry, base + offset), 2048);
        noc_async_write_barrier();
        noc_semaphore_inc(ready, 1);
        cb_pop_front(26, 1);
    }
    noc_async_atomic_barrier();
}

// The reader RISC keeps accepting raw scores. The writer RISC advances
// the sorted queue exclusively, returning a slot only after UNPACK pops it.
inline void receive_sorted(uint32_t count, uint32_t x, uint32_t y, uint32_t stride = 1) {
    const uint32_t first = reinterpret_cast<SortMeta>(get_read_ptr(9))[11];
    uint32_t lane = 0, sweep = 1;
    for (uint32_t i = 0; i < count; ++i) {
        cb_reserve_back(25, 1);
        // Page i-8 has now been popped. For stride 3 the next producer
        // of that slot differs from the previous one. Credit the new one.
        if (i >= sort_depth)
            noc_semaphore_inc(sort_address(first + lane, get_semaphore(queue_sem)), 1);
        noc_semaphore_wait_min(reinterpret_cast<SortMeta>(get_semaphore(sort_signal(lane))), sweep);
        if (++lane == stride) {
            lane = 0;
            ++sweep;
        }
        cb_push_back(25, 1);
    }
    noc_async_atomic_barrier();
}
