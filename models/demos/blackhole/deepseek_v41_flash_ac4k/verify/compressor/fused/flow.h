// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/debug/kernel_profiler.hpp"

namespace cp {
using Word = volatile tt_l1_ptr uint32_t;

inline auto* sem(uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); }
inline uint32_t wait(uint32_t id, uint32_t count = 1) {
    noc_semaphore_wait_min(sem(id), count);
    return *sem(id);
}
// Nonposted atomics must retire before this processor leaves the kernel.
// Only the row workers have independent work to overlap with the response.
inline void signal_async(uint32_t x, uint32_t y, uint32_t id) {
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(id)), 1);
}
inline void signal(uint32_t x, uint32_t y, uint32_t id) {
    signal_async(x, y, id);
    noc_async_atomic_barrier();
}
inline uint64_t rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t address) {
    return noc_index == 0 ? get_noc_multicast_addr(x, y, x + w - 1, y + h - 1, address)
                          : get_noc_multicast_addr(x + w - 1, y + h - 1, x, y, address);
}
template <typename Ptr>
inline uint32_t length(Ptr ctrl) {
    return ctrl[0] && (ctrl[1] == 4 || ctrl[1] == 6) && ctrl[2] < 0x80000000u ? ctrl[1] : 0;
}

// CB18 holds one shared predicate until both DMs and the TRISCs finish.
// Bits 0..23 of the mask correspond to fixed logical rows t=6*u+j.
constexpr uint32_t issued = 1u << 24;
inline bool publish(bool live) {
    cb_reserve_back(18, 1);
    *reinterpret_cast<Word*>(get_write_ptr(18)) = live;
    cb_push_back(18, 1);
    return live;
}
inline bool active() {
    cb_wait_front(18, 1);
    return *reinterpret_cast<Word*>(get_read_ptr(18));
}
inline uint32_t face(uint32_t row) { return (row / 16 * 32 + row % 16) * 32; }
// Each producer owns 32 columns. PACK emits contiguous 64-byte rows
// except on B8 WiK, where retaining two short faces costs less end to end.
// The two DMs split x by slot and y by position within each slot.
// They read the same immutable page, write disjoint rows, then notify
// the hub. The second BF16 page of CB4 begins at byte 2048 of CB0.
#if CP_FOLD
// Each row holds a complete FP32 (V,S) pair in CB0 page 0 and its
// predecessor in page 1. The projection always writes an ordinary tiled
// CS candidate separately. No remote write targets a first-row predecessor.
template <uint32_t side>
inline void rows(uint32_t src, uint32_t col, uint32_t x, uint32_t y) {
    static_assert(CP_FOLD == 1 || CP_FOLD == 3);
    constexpr uint32_t lanes = CP_FOLD == 3 ? 1 : 2;
    constexpr uint32_t slots = CP_FOLD == 1 ? CP_U / 2 : CP_U;
    constexpr uint32_t first_slot = CP_FOLD == 1 ? side * slots : 0;
    constexpr uint32_t first_half = CP_FOLD == 3 ? side : 0;
    const uint32_t offset = get_write_ptr(0) + col * 128;
    for (uint32_t u = first_slot; u < first_slot + slots; ++u) {
#pragma GCC unroll 6
        for (uint32_t j = 0; j < 6; ++j) {
            const uint64_t dst = get_noc_addr(x + j, y + u, offset);
            const uint32_t row = 6 * u + j;
            noc_async_write_one_packet_set_state(dst, 64);
#pragma GCC unroll 2
            for (uint32_t h = first_half; h < first_half + lanes; ++h) {
                const uint32_t ptr = static_cast<uint32_t>(dst) + h * 64;
                noc_async_write_one_packet_with_state(src + face(row) * 2 + h * 1024, ptr);
                if (j)
                    noc_async_write_one_packet_with_state(src + face(row - 1) * 2 + h * 1024, ptr + 4096);
            }
        }
    }
}
#endif
template <uint32_t side, bool index = false>
inline void scatter(uint32_t src, uint32_t col, uint32_t x, uint32_t y) {
    // At U=1 split the six positions across the two movers. Dividing
    // the single slot by two would leave all six consumers unwritten.
    constexpr bool split_positions = index || CP_U == 1;
    constexpr uint32_t height = split_positions ? CP_U : CP_U / 2;
    constexpr uint32_t width = split_positions ? 3 : 6;
    constexpr uint32_t begin_u = split_positions ? 0 : side * height;
    constexpr uint32_t begin_j = split_positions ? side * width : 0;
    const uint32_t offset = get_write_ptr(0) + (index ? 2048 : 0) + col * 64;
    for (uint32_t u = begin_u; u < begin_u + height; ++u) {
#pragma GCC unroll 6
        for (uint32_t j = begin_j; j < begin_j + width; ++j) {
            const uint64_t dst = get_noc_addr(x + j, y + u, offset);
            if constexpr (!index || CP_U == 4) {
                noc_async_write_one_packet(src + (6 * u + j) * 64, dst, 64);
            } else {
                const uint32_t start = src + face(6 * u + j);
                noc_async_write_one_packet(start, dst, 32);
                noc_async_write_one_packet(start + 512, dst + 32, 32);
            }
        }
    }
}
// Store two contiguous SFPU half-vectors into separate faces of a BF16 tile.
inline void pair(uint32_t src, uint64_t dst) {
    noc_async_write_one_packet_set_state(dst, 32);
    noc_async_write_one_packet_with_state(src, static_cast<uint32_t>(dst));
    noc_async_write_one_packet_with_state(src + 32, static_cast<uint32_t>(dst) + 512);
}
}  // namespace cp
