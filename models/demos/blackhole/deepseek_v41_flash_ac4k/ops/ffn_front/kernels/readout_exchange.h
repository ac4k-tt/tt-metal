// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "valid.h"

// Rank k owns one [rank, position] row, at the same L1 offset everywhere.
// Offsets 1..16 and 17..31 are disjoint cyclic permutations, so every
// destination receives 16 reader notifications and 15 writer notifications.
template <uint32_t T, uint32_t Begin, uint32_t End, bool Wide>
inline void send_partials(uint32_t k, uint32_t x0, uint32_t y0, uint32_t src) {
    for (uint32_t d = Begin; d < End; ++d) {
        const uint32_t rank = (k + d) % 32;
        const uint64_t dst = get_noc_addr(readout_x<Wide>(x0, rank), readout_y<Wide>(y0, rank), src);
        if constexpr (T > 16) {
            noc_async_write_one_packet_set_state(dst, 64);
            noc_async_write_one_packet_with_state(src, src);
            noc_async_write_one_packet_with_state(src + 1024, src + 1024);
        } else {
            noc_async_write_one_packet(src, dst, 64);
        }
    }
}

// Each path waits for its payload ACKs before issuing atomic arrivals.
template <uint32_t Begin, uint32_t End, bool Wide>
inline void signal_partials(uint32_t k, uint32_t x0, uint32_t y0, uint32_t sem) {
    for (uint32_t d = Begin; d < End; ++d) {
        const uint32_t rank = (k + d) % 32;
        noc_semaphore_inc(get_noc_addr(readout_x<Wide>(x0, rank), readout_y<Wide>(y0, rank), sem), 1);
    }
}

// One sender, no loopback. The ordered rows are contiguous. Split
// columns at any gap in the logical-to-NoC translation.
template <typename Send>
inline void each_readout_range(uint32_t xs, uint32_t y, Send send) {
    uint32_t lo = 0;
    for (uint32_t hi = 1; hi <= 8; ++hi) {
        if (hi < 8 && readout_x<true>(xs, hi) == readout_x<true>(xs, hi - 1) + 1)
            continue;
        const uint32_t count = (hi - lo) * 4 - (lo == 0);
        send(readout_x<true>(xs, lo), readout_x<true>(xs, hi - 1), count);
        lo = hi;
    }
}

// First, fill the 4 consecutive matrix rows of our group. Then send
// that same stripe to the matching worker in each other group. No
// reduction is performed here: the FP32 tile has the same row order.
template <uint32_t T, bool Writer>
inline void share_rows(uint32_t k, uint32_t x0, uint32_t y0, uint32_t src) {
    constexpr uint32_t group = 4;
    constexpr uint32_t count = 32 / group;
    constexpr uint32_t across = !Writer ? 1 : group / 2 + 1;
    constexpr uint32_t limit = !Writer ? group / 2 + 1 : group;
    auto peer = [&](uint32_t distance) { return k - k % group + (k + distance) % group; };
    auto send = [&](uint32_t from, uint32_t rank, uint32_t rows) {
        const uint64_t dst = get_noc_addr(readout_x<true>(x0, rank), readout_y<true>(y0, rank), from);
        if constexpr (T == 24) {
            noc_async_write_one_packet_set_state(dst, 64 * rows);
            noc_async_write_one_packet_with_state(from, from);
            noc_async_write_one_packet_with_state(from + 1024, from + 1024);
        } else {
            noc_async_write_one_packet(from, dst, 64 * rows);
        }
    };
    auto notify = [&](uint32_t rank, uint32_t id) {
        noc_semaphore_inc(get_noc_addr(readout_x<true>(x0, rank), readout_y<true>(y0, rank), get_semaphore(id)), 1);
    };
#pragma GCC unroll 2
    for (uint32_t i = across; i < limit; ++i) send(src, peer(i), 1);
    noc_async_write_barrier();
#pragma GCC unroll 2
    for (uint32_t i = across; i < limit; ++i) notify(peer(i), 2);

    // A fast remote group may announce its stripe while our own
    // group is still filling. Use separate arrival counters.
    constexpr uint32_t first = !Writer ? 1 : count / 2 + 1;
    constexpr uint32_t last = !Writer ? count / 2 + 1 : count;
    if constexpr (first < last) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), group - 1);
        const uint32_t line = src - 64 * (k % group);
        auto dest = [&](uint32_t i) { return (k + i * group) % 32; };
#pragma GCC unroll 4
        for (uint32_t i = first; i < last; ++i) send(line, dest(i), group);
        noc_async_write_barrier();
#pragma GCC unroll 4
        for (uint32_t i = first; i < last; ++i) notify(dest(i), 0);
    }
}
