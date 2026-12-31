// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

#ifndef CP_DEPTH
#define CP_DEPTH 4
#endif
FORCE_INLINE bool read_columns() {
    constexpr uint32_t bytes = CP_BURST * 1088;
    static_assert(160 % CP_BURST == 0 && CP_BURST <= 15);
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t base = get_common_arg_val<uint32_t>(0) + col / 8 * 1088;
    const uint64_t start = get_noc_addr_from_bank_id<true>(col % 8, base);
    cb_reserve_back(23, 160);
    // L20 has two columns per bank. The second uses the complementary VC.
    constexpr bool paired = CP_LOCAL && CP_RATIO == 1;
    const uint32_t vc = paired ? (col ^ (3 * (col / 8))) % 4 : (CP_U == 4 ? col % 4 : (col / 8 + col % 8) % 4);
    noc_async_read_one_packet_set_state<true>(start, 1088, vc);
    const uint32_t dst = get_write_ptr(23);
    constexpr uint32_t depth = CP_DEPTH, packets = 160 / CP_BURST;
    static_assert(depth > 0 && depth <= 15 && depth <= packets);
    if constexpr (paired) {
        // L20 is activation limited. The relay already has the live mask
        // before the first h stripe, so an idle group reads no Wc at all.
        DeviceZoneScopedN("CP_PREDICATE");
        if (cp::wait(7) == 1)
            return false;
    }
    DeviceZoneScopedN("CP_WEIGHT");
    for (uint32_t i = 0; i < packets; ++i) {
        noc_async_read_set_trid(1 + i % depth);
        // One projection column per worker, K-major in the prefill matrix.
        for (uint32_t j = 0; j < CP_BURST; ++j) {
            const uint32_t k = i * CP_BURST + j;
            noc_async_read_one_packet_with_state(
                static_cast<uint32_t>(start) + k * (2 * CP_RATIO) * 1088, dst + k * 1088);
        }
        if (i + 1 >= depth) {
            // At depth one, polling the outstanding count immediately
            // after issue can still see zero. Match received responses
            // against issued reads before publishing the page to UNPACK.
            if constexpr (depth == 1) {
                noc_async_read_barrier();
            } else {
                noc_async_read_barrier_with_trid(1 + (i + 1) % depth);
            }
            cb_push_back(23, CP_BURST);
        }
        if (!paired && i + 1 == 40 / CP_BURST) {
            cb_wait_front(18, 1);
            if (!*reinterpret_cast<cp::Word*>(get_read_ptr(18))) {
                noc_async_read_set_trid(0);
                noc_async_read_barrier();
                return false;
            }
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t i = packets - depth + 1; i < packets; ++i) {
        noc_async_read_barrier_with_trid(1 + i % depth);
        cb_push_back(23, CP_BURST);
    }
    noc_async_read_barrier();
    return true;
}

void kernel_main() {
    if (!read_columns())
        return;
    // Once W has drained, NoC0 can transfer one part of the projection.
    // Never pop CB16. The other data mover reads that same final page.
    cb_wait_front(16, 1);
    DeviceZoneScopedN("CP_CANDIDATE");
    const uint32_t col = get_arg_val<uint32_t>(0), src = get_read_ptr(16);
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);
    if constexpr (CP_RATIO == 2) {
#if CP_FOLD
        cp::rows<1>(src, col, get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2));
#else
        const uint64_t peer = get_noc_addr(x, y, get_write_ptr(0) + col / 16 * 4096);
        // Shift the previous value/score by one row only within its own
        // six-row slot. t=15 -> 16 crosses the vertical face boundary.
        DeviceZoneScopedN("CP_SHIFT");
        auto copy = [&](uint32_t row, uint32_t count) {
#pragma GCC unroll 2
            for (uint32_t h = 0; h < 2; ++h) {
                noc_async_write_one_packet(
                    src + cp::face(row) * 2 + h * 1024, peer + cp::face(row + 1) * 2 + h * 1024, 64 * count);
            }
        };
        copy(0, 5);
        if constexpr (CP_U >= 2)
            copy(6, 5);
        if constexpr (CP_U == 4) {
            copy(12, 3);
            copy(15, 1);
            copy(16, 1);
            copy(18, 5);
        }
#endif
    } else {
        cp::scatter<1>(src, col, get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2));
    }
    noc_async_write_barrier();
    cp::signal(x, y, 0);
}
