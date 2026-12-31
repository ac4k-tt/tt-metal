// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chunk.h"
#include "multicast.h"
#include "slots.h"
#include "api/dataflow/dataflow_api.h"

#if AF_GATHER_BITMAP
inline void wait_gather_bitmap(uint32_t end, uint32_t suffix) {
    const GatherBit bit = gather_bit(end - 1, suffix);
    auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(bit.id));
    noc_semaphore_wait_min(word, bit.threshold);
}
#endif

inline uint32_t relay_tile_bytes() { return AF_ROWS == 12 ? 1024 : 2048; }

// The dedicated data buffer is private to one sender throughout
// relay() or relay_tail(). Both the ready words and the optional
// compression release go through the separate register-write buffer.
// A shared buffer must be reinitialized after each semaphore.
template <bool noc0>
constexpr bool relay_trim() {
    return false;
}

template <bool noc0, bool per_group = false, typename Rectangle>
inline void relay_init(Rectangle rect) {
    if constexpr (relay_trim<noc0>() && per_group == (write_cmd_buf == write_reg_cmd_buf)) {
        h_multicast_route(rect(0));
    }
}

template <bool noc0, typename Rectangle>
inline void relay_data(uint32_t first, uint32_t count, uint32_t bytes, Rectangle rect) {
    noc_async_write_multicast<relay_burst_bytes(AF_PUBLISH_H, false)>(first, rect(first), count * bytes, 28);
}

template <bool noc0>
inline void relay_ready(uint32_t flag, uint64_t destination, uint32_t end, uint32_t& queued) {
    // Data and its release word follow the same route on the same VC.
    // Wait for source consumption before recycling any line in the batch.
    queue_release<noc0, AF_QUEUE_H>(
        queued,
        end,
        [&](uint32_t offset) {
            const uint32_t word = offset ? get_write_ptr(12) + offset : flag;
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word), end);
            noc_semaphore_set_multicast(word, destination, 28);
        },
        []() { noc_async_writes_flushed(); });
}
