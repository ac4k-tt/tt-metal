// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

#include "resolve.h"

template <uint32_t begin, uint32_t end>
inline void resolve_range(uint32_t packets) {
    const bool narrow = reinterpret_cast<ResolvePtr>(get_read_ptr(9))[8];
    decode_positions<begin, end>(
        packets,
        reinterpret_cast<ResolvePtr>(get_read_ptr(18)),
        reinterpret_cast<ResolvePtr>(get_write_ptr(12)),
        narrow);
}

inline void publish_prefixes(uint32_t rx, uint32_t owner) {
    // The upper 2 KiB of CB18 are unused by the 512 positions.
    // Publish the eight counts there, keeping CB9's arrival order
    // intact. Each reader owns a disjoint slice of the lower half.
    cb_reserve_back(18, 1);
    auto* counts = reinterpret_cast<ResolvePtr>(get_write_ptr(18)) + 512;
    (void)owner;
    auto* scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rx);
    indexer::ranked_prefix::select(scores, counts);
    cb_push_back(18, 1);
}

// The ingress RISC is free once all score tiles have reached the merger.
// Both readers retain CB18. Only the egress RISC publishes CB12.
inline void resolve_upper(uint32_t packets) {
    cb_wait_front(18, 1);
    share_positions<1>(reinterpret_cast<ResolvePtr>(get_read_ptr(9)));
}

inline void resolve_and_sort(uint32_t packets, uint32_t out) {
    cb_wait_front(18, 1);
    auto* meta = reinterpret_cast<ResolvePtr>(get_read_ptr(9));
    meta[24] = packets;
    meta[25] = get_read_ptr(18);
    meta[26] = get_write_ptr(12);
    share_positions<0>(meta);
    cb_push_back(12, 1);
    cb_wait_front(19, 1);
}
