// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gather_layout.hpp"

// Modes 2..4 visit all eight readers of the first three-hop packets
// before visiting the remaining readers. Rotate within each half so the
// sixteen publishers do not all target a single receiver at once.
// Return a relative offset for peer_addr, never an absolute reader id.
constexpr uint32_t woa_notice_offset(uint32_t me, uint32_t i, uint32_t mode) {
    const bool priority = mode == 2 || (mode == 3 && (me & 1)) || (mode == 4 && !(me & 1));
    if (!priority)
        return i;
    const uint32_t target = ((i & 8) ^ 8) | ((me + i) & 7);
    return (target + 16 - me) & 15;
}

// Physical WoA lane -> logical 64-column group. The host shuffles only
// the output columns of WoA. WoB still consumes K in ascending order.
constexpr uint32_t gathered_column(uint32_t source) { return source; }

// Both readers gather the same sixteen immutable shards. Use one
// transaction id per band over *all* observations of the ready set.
// A bit can be seen on many polls but can trigger only one read per band.
template <uint32_t bands, class Poll, class Notice, class Select, class Read, class Fence>
inline uint32_t gather_on_ready(uint32_t first, Poll poll, Notice notice, Select select_band, Read read, Fence fence) {
    uint32_t pending = 0xffff, batches = 0;
    while (pending) {
        const uint32_t batch = poll() & pending;
        if (!batch)
            continue;
        const bool initial = pending == 0xffff;
        pending ^= batch;
        ++batches;
        notice(batch, initial, !pending);
        for (uint32_t m = 0; m < bands; ++m) {
            select_band(m);
#pragma GCC unroll 4
            for (uint32_t peer = 0; peer < 16; ++peer) {
                const uint32_t col = (first + peer) & 15;
                if (batch & (1u << col))
                    read(m, peer, col);
                // Leave a few requests from the next row group in flight.
                if (!pending && m && peer == 3)
                    fence(m - 1);
            }
        }
    }
    return batches;
}
