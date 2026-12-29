// SPDX-License-Identifier: Apache-2.0
#include "score_layout.h"
#include "block_control.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "merge_output.h"

#include "presort_io.h"

void kernel_main() {
    constexpr auto out_arg = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_arg, get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t rx = get_write_ptr(11);
    const uint32_t tx = get_read_ptr(8);
    const uint32_t flags = get_common_arg_val<uint32_t>(5);
    const uint32_t link_x = get_arg_val<uint32_t>(1), link_y = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(0);
    cb_wait_front(9, 1);
    auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(9));
    const uint32_t chunks = meta[0], rank = meta[2];
    const bool owner = meta[10];
    const uint64_t published = safe_get_noc_addr(link_x, link_y, flags + (row >> 1) * 16);
    const bool narrow = meta[8] != 0;
    if (chunks) {
#ifdef LOCAL_PRESORT
        if (meta[9])
#endif
            receive_sorted(chunks, get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), meta[9]);
        if (narrow)
            cb_wait_front(27, 1);
        else
            cb_wait_front(17, 1);
        cb_wait_front(22, 1);
        const uint32_t payload = get_read_ptr(22);
        const uint32_t score_data = payload;
        auto transfer = [&](uint64_t dest) {
            noc_async_write_one_packet(score_data, dest, kScoreBytes);
            if (narrow)
                noc_async_write_one_packet(get_read_ptr(27), dest + kScoreBytes, 1024);
            else
                noc_async_write_one_packet(get_read_ptr(17), dest + kScoreBytes, 2048);
        };
        // Keep the owner's local pair. Its transmit slot will hold final
        // IDs. Other ranks only need the final result in their RX slots.
        if (owner)
            transfer(get_noc_addr(rx + rank * kPairBytes));
        else
            transfer(safe_get_noc_addr(link_x, link_y, tx + (row >> 1) * kPairBytes));
        noc_async_write_barrier();
        if (owner)
            cb_push_back(10, 1);
    }
    // Exactly one transmit flag for every reserved row, including idle rows.
    if (!owner || !chunks)
        noc_semaphore_inc(published, chunks ? (narrow ? 3 : 1) : 2);
    noc_async_atomic_barrier();
    uint32_t dest = get_write_ptr(14);
    if (chunks) {
        if (!owner) {
            // Only this ranker's owner can write the sorted ID array.
            noc_semaphore_wait(reinterpret_cast<BlockMeta>(get_semaphore(2)), 1);
            dest = rx;
        } else {
            resolve_and_sort(rx, dest);
            dest = get_read_ptr(19);
            noc_async_write_one_packet(dest, safe_get_noc_addr(link_x, link_y, tx + (row >> 1) * kPairBytes), 2048);
            noc_async_write_barrier();
            noc_semaphore_inc(published, 4);
            noc_async_atomic_barrier();
        }
    } else {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
        const uint32_t length = meta[3];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 512; ++i) p[i] = i < length ? i : 0xffffffff;
    }
    noc_async_write_one_packet(dest, out.get_noc_addr(row), 2048);
    noc_async_write_barrier();
#ifdef BUILD_BLOCKS
    const uint32_t mask = get_common_arg_val<uint32_t>(6);
    const uint32_t capacity = get_common_arg_val<uint32_t>(7);
    const uint32_t blocks = (meta[3] + 7) / 8;
    if (blocks > kBlockItems) {
        const uint32_t used = bitmap_bytes(blocks);
        clear_l1(mask + used, capacity - used);
        noc_semaphore_wait(reinterpret_cast<BlockMeta>(get_semaphore(4)), (used + kChunkBytes - 1) / kChunkBytes);
        noc_async_write_barrier();
    } else {
        // N<=16384 keeps the exact visible prefix, including zero for idle
        // rows. This also clears stale tails when a slot is reassigned.
        write_prefix(mask, capacity, blocks);
    }
#endif
}
