// SPDX-License-Identifier: Apache-2.0
#include "score_layout.h"
#include "block_control.h"
#include "merge_output.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

#include "presort_io.h"
#include "page_group.h"

void kernel_main() {
    constexpr uint32_t W = get_compile_time_arg_val(0), group = get_compile_time_arg_val(1);
    constexpr uint32_t U = get_compile_time_arg_val(2), ratio = get_compile_time_arg_val(3);
    constexpr auto c_arg = TensorAccessorArgs<4>();
    const auto ctrl = TensorAccessor(c_arg, get_common_arg_val<uint32_t>(0), 32);
    const uint32_t flags = get_common_arg_val<uint32_t>(1);
    const uint32_t row = get_arg_val<uint32_t>(0), u = row / 6, r = row % 6;
    const uint32_t base = get_write_ptr(8), mailbox = get_write_ptr(9);
    for (uint32_t j = 0; j < U; ++j) {
        noc_async_read_one_packet(ctrl.get_noc_addr(j), mailbox + j * 64, 32);
    }
    noc_async_read_barrier();
    auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox);
    const uint32_t rank = meta[u * 16 + 3];
    const uint32_t n = meta[u * 16] ? meta[u * 16 + 1] : 0;
    const uint32_t position = meta[u * 16 + 2];
    const uint32_t live = indexer::visible_rows(meta + u * 16);
    const uint32_t valid = r < n ? indexer::row_end(position, r, live) / ratio : 0;
    const uint32_t span = (position + live) / ratio;
    const uint32_t length = (valid + 7 - rank) / 8;
    uint32_t max_local = 512;
    uint32_t max_entries = 0;
    for (uint32_t j = 0; j < U; ++j) {
        if (meta[j * 16]) {
            const uint32_t end = (meta[j * 16 + 2] + indexer::visible_rows(meta + j * 16)) / ratio;
            max_entries = end > max_entries ? end : max_entries;
            const uint32_t extent = (end + 7 - rank) / 8;
            if (extent > max_local)
                max_local = extent;
        }
    }
#ifdef LOCAL_PRESORT
    const auto presort = indexer::page_group<U, true>(meta, u, r, ratio);
#else
    const auto presort = indexer::page_group<U>(meta, u, r, ratio);
#endif
    if (max_local > W)
        max_local = W;
    meta[13] = (max_local + 511) / 512;
    // Skip whole pages of sentinels only once the row has 512 local
    // values. Preserve the original partial page and the order of all
    // comparisons with data. Short rows retain the exact padded ID list.
    if (length >= 512) {
        const uint32_t per_slot = ((length + 511) / 512) * 512;
        max_local = per_slot < max_local ? per_slot : max_local;
    }
    const uint32_t groups = r < n && span > 512 ? ((span + 7 - rank) / 8 + group * 32 - 1) / (group * 32) : 0;
    const uint32_t chunks = valid > 512 ? (max_local + 511) / 512 : 0;
    meta[0] = chunks;
    meta[1] = indexer::page_header((max_local - 1) % 512 + 1, max_entries);
    meta[2] = rank;
    meta[3] = valid;
    meta[10] = rank == merge_owner(row);
    meta[8] = compact_packet(valid, max_entries);
    meta[4] = get_arg_val<uint32_t>(5);
    meta[5] = get_arg_val<uint32_t>(6);
    meta[6] = base;
    meta[7] = get_write_ptr(25);
    meta[9] = presort.count;
    meta[11] = presort.first;
    uint64_t ready[4];
    // CB9[16:24] remains private to the reader until the header write
    // for the last lane has drained. L20 bitmap data starts at word 16
    // in the remote CB24, outside these 32 bytes.
    for (uint32_t i = 0; i < 8; ++i) meta[16 + i] = meta[i];
    meta[19] = presort.count;
    for (uint32_t lane = 0; lane < presort.count; ++lane) {
        const uint32_t xy = sort_endpoint(presort.first + lane);
        const uint32_t hx = xy >> 8, hy = xy & 255;
        ready[lane] = safe_get_noc_addr(hx, hy, get_semaphore(ready_sem));
        meta[18] = lane;
        noc_async_write_one_packet(mailbox + 64, safe_get_noc_addr(hx, hy, get_arg_val<uint32_t>(7)), 32);
        noc_async_write_barrier();
        noc_semaphore_inc(ready[lane], 1);
    }
    uint32_t sender = 0;
    init_positions(meta);
    cb_push_back(9, 1);
    constexpr uint32_t per_chunk = 16 / group;
    const uint32_t signals = (groups + per_chunk - 1) / per_chunk;
#ifdef BUILD_BLOCKS
    const uint32_t needed = valid > 16384 ? (((valid - 1) / 8) + 511) / 512 : 0;
    const uint64_t source_ready = safe_get_noc_addr(
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_common_arg_val<uint32_t>(4) + 16 * (kSourceReady + row / 2));
#endif
    // Pages entirely past the slot end never receive writes. Replicate
    // their neutral value while earlier scores are still being computed.
    if (signals < chunks) {
        const uint32_t pad = get_write_ptr(23);
        auto* fill = reinterpret_cast<BlockMeta>(pad);
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 256; ++i) fill[i] = 0xf149f149;
        for (uint32_t i = signals; i < chunks; ++i) {
            noc_async_write_one_packet(pad, get_noc_addr(base + i * indexer::score_stride), 1024);
        }
    }
    for (uint32_t i = 0; i < chunks || i < signals; ++i) {
        if (i < signals) {
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags + 16 * i);
            const uint32_t remain = groups - i * per_chunk;
            noc_semaphore_wait(flag, remain < per_chunk ? remain : per_chunk);
            noc_semaphore_set(flag, 0);
        }
        if (i < chunks) {
            // A partially populated chunk at the end of a short user's row
            // must not inherit the preceding invocation's scores.
            if (i == signals)
                noc_async_write_barrier();
            if (i < signals && i * 512 + 512 > length) {
                auto* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + i * indexer::score_stride);
                for (uint32_t j = length > i * 512 ? length - i * 512 : 0; j < 512; ++j) p[j] = 0xf149;
            }

#ifdef LOCAL_PRESORT
            if (!presort.count) {
                cb_push_back(8, 1);
            } else
#endif
            {
                noc_semaphore_inc(ready[sender], 1);
                if (++sender == presort.count)
                    sender = 0;
            }
#ifdef BUILD_BLOCKS
            // The inbox is a full row, not a ring. Sorting can consume a
            // page immediately, while its immutable scores feed the owner.
            if (i < needed && ((i & 3) == 3 || i + 1 == needed)) {
                {
                    noc_semaphore_inc(source_ready, 1);
                }
            }
#endif
        }
    }
    noc_async_atomic_barrier();
    if (!meta[10])
        return;
    if (chunks) {
        const uint32_t rx = get_write_ptr(11);
#ifdef BUILD_BLOCKS
        const uint32_t arrivals = get_common_arg_val<uint32_t>(5);
#else
        const uint32_t arrivals = get_common_arg_val<uint32_t>(4);
#endif
        // CB9[16:24] held the outgoing presort headers. Their writes
        // completed before selection began. Reuse these words for the
        // permutation, leaving the RX score/ID slots in rank order.
        static_assert(kPairBytes == 4096);
        auto publish = [&](uint32_t step, uint32_t source) {
            cb_reserve_back(11, 1);
            meta[16 + step] = source;
            cb_push_back(11, 1);
        };
        cb_wait_front(10, 1);
        publish(0, rank);
        uint32_t count = 1;
        // Each source signals exactly once in a dispatch. Clearing
        // its word consumes that signal. The local source uses CB10.
        while (count < 8) {
            invalidate_l1_cache();
            for (uint32_t c = 0; c < 8; ++c) {
                auto* ready = reinterpret_cast<BlockMeta>(arrivals + 16 * c);
                if (c != rank && *ready) {
                    noc_semaphore_set(ready, 0);
                    publish(count++, c);
                }
            }
        }
        publish_prefixes(rx, rank);
        resolve_upper(rx);
    }
}
