// SPDX-License-Identifier: Apache-2.0
#include "score_layout.h"
#include "transport.h"
#ifdef BLOCK_PACKETS
#include "block_stream.h"
#endif
#include "peak_inbox.h"
#ifdef FUSED_BLOCK_SORT
#include "block_jobs.h"
#endif
#include "api/debug/kernel_profiler.hpp"
#include "fanout.h"

// Even and odd rows travel on separate routing planes. Each invocation is
// credited independently by every source. A fast, idle rank cannot satisfy
// another rank's credit by advancing one invocation early.
void kernel_main() {
    namespace fab = tt::tt_fabric;
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    const uint32_t tx = get_write_ptr(8);
    // Same CB descriptor on all local rankers and both links.
    const uint32_t rx = get_write_ptr(11);
    const uint32_t flags = get_arg_val<uint32_t>(2), scores = get_write_ptr(8);
    const uint32_t rank = get_arg_val<uint32_t>(4), link = get_arg_val<uint32_t>(5);
    const uint32_t x = get_arg_val<uint32_t>(6), y = get_arg_val<uint32_t>(7);
    const uint32_t connections = get_arg_val<uint32_t>(9);
#ifdef BUILD_BLOCKS
    constexpr uint32_t U = get_compile_time_arg_val(1), stripe = get_compile_time_arg_val(2);
    constexpr uint32_t stores = get_compile_time_arg_val(3), mask_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t groups = (6 * U + 7) / 8, extra = row_base + rows, peak_base = extra + 4;
    constexpr auto ctrl_arg = TensorAccessorArgs<5>();
    const auto ctrl = TensorAccessor(ctrl_arg, get_arg_val<uint32_t>(extra), 32);
    const uint32_t mask = get_arg_val<uint32_t>(extra + 1);
    const uint32_t ready = get_arg_val<uint32_t>(extra + 2);
    const uint32_t replies = get_write_ptr(8) + get_arg_val<uint32_t>(extra + 3);
#ifndef STREAM_BLOCKS
    const uint32_t scratch = get_write_ptr(23);
#endif
#ifdef STREAM_BLOCKS
    cb_reserve_back(9, 1);
#endif
    auto* meta = read_controls<U>(ctrl, get_write_ptr(9));
#ifdef STREAM_BLOCKS
    cb_push_back(9, 1);
#endif
#ifdef FUSED_BLOCK_SORT
    size_t pos = peak_base + indexer::BlockJobs<groups>::workers;
#else
    size_t pos = peak_base + groups * (1 + stores);
#endif
#else
    size_t pos = row_base + rows;
#endif
    const uint32_t extents = get_arg_val<uint32_t>(pos++);
    const uint32_t arrivals = get_arg_val<uint32_t>(pos++);
    auto conn = fab::RoutingPlaneConnectionManager::build_from_args<
        fab::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION>(pos, connections);
    auto* hdr = PacketHeaderPool::allocate_header();
    Fanout tree;
    tree.prepare(conn, connections, extents);
    auto flag = [=](uint32_t idx) { return reinterpret_cast<BlockMeta>(flags + 16 * idx); };
    const uint32_t epoch = *flag(kEpoch) + 1;
    const uint64_t credit = safe_get_noc_addr(x, y, flags + (kCredit + rank) * 16, 0);
    auto broadcast = [&](uint32_t src, uint32_t bytes, uint64_t dest, uint64_t signal, uint32_t offset) {
        if (tree.branches) {
            tree.send(conn, src, bytes, dest, signal);
            return;
        }
        for (uint32_t c = 0; c < 7; ++c)
            send_or_copy(conn, hdr, rank, rank ^ (1 + (c + offset) % 7), src, bytes, dest, signal);
    };
    {
        // The local FW clocks need not agree. Every peer starts this scope
        // before the matching credit can arrive on this route.
        DeviceZoneScopedN("IDX32_CREDIT");
        broadcast(0, 0, 0, credit, 0);
        for (uint32_t c = 1; c < 8; ++c) {
            noc_semaphore_wait_min(flag(kCredit + (rank ^ c)), epoch);
        }
        *flag(kEpoch) = epoch;
    }

    auto emit_pair = [&](uint32_t j) {
        auto* arrived = flag(j);
        const uint32_t state = *arrived;
        noc_semaphore_set(arrived, 0);
        if (state == 1 || state == 3) {
            // Keep the RX/TX stride even for a row with 16-bit slots.
            const uint32_t bytes = kScoreBytes + (state == 3 ? 1024 : 2048);
            const uint32_t target = get_arg_val<uint32_t>(row_base + j);
            const uint64_t dest = remote_address(target, rx + rank * kPairBytes);
            const uint64_t signal = remote_address(target, arrivals + rank * 16);
            send_or_copy(conn, hdr, rank, merge_owner(j * 2 + link), tx + j * kPairBytes, bytes, dest, signal);
        }
        if (state == 4) {
            {
                const uint32_t target = get_arg_val<uint32_t>(row_base + j);
                broadcast(
                    tx + j * kPairBytes, 2048, remote_address(target, rx), remote_address(target, get_semaphore(2)), j);
            }
        }
    };
#ifdef BUILD_BLOCKS
    auto has_mask = [&](uint32_t row, uint32_t blocks) {
        return blocks > kBlockItems && mask_start(row, link) < bitmap_bytes(blocks);
    };
    auto emit_mask = [&](uint32_t g, uint32_t row, uint32_t blocks) {
        auto* available = flag(kReplyReady + g);
        noc_semaphore_set(available, 0);
        const uint32_t target = get_arg_val<uint32_t>(row_base + row / 2);
        const uint32_t total = bitmap_bytes(blocks);
        const uint64_t signal = remote_address(target, get_semaphore(4));
        for (uint32_t i = mask_start(row, link); i < total; i += kMaskStep) {
            const uint32_t len = total - i < kChunkBytes ? total - i : kChunkBytes;
            const uint64_t dest = remote_address(target, mask + i);
            auto addr = replies + g * mask_bytes + i;
            send_or_copy(conn, hdr, rank, rank, addr, len, dest, signal);
            broadcast(addr, len, dest, signal, 0);
        }
    };
#endif

    // Arrival order is not candidate order. The row and source determine
    // each destination offset. Consume each flag exactly once.
    uint32_t pairs = (1u << rows) - 1, masks = 0;
#ifdef BUILD_BLOCKS
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t row = indexer::block_row(rank + 8 * g);
        if (has_mask(row, visible_blocks<U>(meta, row)))
            masks |= 1u << g;
    }
#endif
    auto drain = [&]([[maybe_unused]] bool one = false) {
        invalidate_l1_cache();
        for (uint32_t j = 0; j < rows && pairs; ++j) {
            if ((pairs & (1u << j)) && *flag(j)) {
                emit_pair(j);
                pairs &= ~(1u << j);
#ifdef BLOCK_PRIORITY
                if (one)
                    return;
#endif
            }
        }
#ifdef BUILD_BLOCKS
        for (uint32_t g = 0; g < groups && masks; ++g) {
            if ((masks & (1u << g)) && *flag(kReplyReady + g)) {
                const uint32_t row = indexer::block_row(rank + 8 * g);
                emit_mask(g, row, visible_blocks<U>(meta, row));
                masks &= ~(1u << g);
#ifdef BLOCK_PRIORITY
                if (one)
                    return;
#endif
            }
        }
#endif
    };

#ifdef BUILD_BLOCKS
    // e=8*b+c. The newest block is pinned at the owner, so only complete
    // blocks 0..B-2 need a maximum over the eight source chips.
#if defined(PLAN_BLOCK_ROUTES)
    auto* routes = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(20));
    indexer::BlockJobs<groups>::plan(routes, link, [&](uint32_t row) { return visible_blocks<U>(meta, row); });
#endif
    auto forward = [&](uint32_t row, [[maybe_unused]] uint32_t off, uint32_t bytes, uint32_t payload) {
#if defined(FUSED_BLOCK_SORT)
#ifdef PLAN_BLOCK_ROUTES
        const auto target = indexer::BlockJobs<groups>::lookup(routes, row, off, rank);
#else
        const auto target =
            indexer::BlockJobs<groups>::target(row, off, rank, [&](uint32_t t) { return visible_blocks<U>(meta, t); });
#endif
        const uint32_t peak = get_arg_val<uint32_t>(peak_base + target.worker);
        const uint32_t store = peak, dest_rank = target.rank;
        const uint32_t slot = get_read_ptr(20) + target.offset, flag_addr = ready + target.flag;
#else
        const uint32_t group = row / 8, dest_rank = indexer::block_rank(row);
        const uint32_t flag_addr = ready + 16 * (off / kBlockItems);
        const uint32_t peak = get_arg_val<uint32_t>(peak_base + group);
        uint32_t store, slot;
        {
            store = get_arg_val<uint32_t>(peak_base + groups + group * stores + off / stripe);
            slot = get_read_ptr(20) + (rank * stripe + off % stripe) * 2;
        }
#endif
#ifdef BLOCK_PACKETS
        send_or_copy<true>(
            conn, hdr, rank, dest_rank, payload, bytes, remote_address(store, slot), remote_address(peak, flag_addr));
#else
        send_or_copy(
            conn, hdr, rank, dest_rank, payload, bytes, remote_address(store, slot), remote_address(peak, flag_addr));
#endif
    };
#ifdef STREAM_BLOCKS
    uint32_t total = 0;
    for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t blocks = visible_blocks<U>(meta, 2 * j + link);
        if (blocks > kBlockItems)
            total += (blocks - 2 + kBlockItems) / kBlockItems;
    }
    auto progress = [&]([[maybe_unused]] uint32_t i) {
        if (!cb_pages_available_at_front(23, 1)) {
            do {
                drain(true);
            } while (!cb_pages_available_at_front(23, 1));
        }
#if !defined(BLOCK_PRIORITY)
        if (i % 4 == 0) {
            drain();
        }
#endif
    };
#ifdef BLOCK_PACKETS
    indexer::consume_block_pages<BLOCK_PACKETS>(
        total,
        progress,
        [&](uint32_t payload, uint32_t row, uint32_t off, uint32_t bytes, uint32_t) {
            forward(row, off, bytes, payload);
        },
        [&]([[maybe_unused]] uint32_t n) { noc_async_writes_flushed(); });
#else
    for (uint32_t i = 0; i < total; ++i) {
        progress(i);
        cb_wait_front(23, 1);
        const uint32_t payload = get_read_ptr(23);
        auto* header = reinterpret_cast<BlockMeta>(payload + kChunkBytes);
        forward(header[0], header[1], header[2], payload);
        cb_pop_front(23, 1);
    }
#endif
#else
    uint32_t longest = 0;
    for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t blocks = visible_blocks<U>(meta, 2 * j + link);
        if (blocks > longest)
            longest = blocks;
    }
    for (uint32_t off = 0; longest > kBlockItems && off < longest - 1; off += kBlockItems) {
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t row = 2 * j + link;
            const uint32_t blocks = visible_blocks<U>(meta, row);
            if (blocks <= kBlockItems || off >= blocks - 1)
                continue;
            auto* source = flag(kSourceReady + j);
            invalidate_l1_cache();
            while (*source < off / kBlockItems + 1) {
                drain();
                invalidate_l1_cache();
            }
            const uint32_t remain = blocks - 1 - off;
            if (remain <= kBlockItems)
                noc_semaphore_set(source, 0);
            const uint32_t bytes = remain < kBlockItems ? ((remain * 2 + 31) & ~31u) : kChunkBytes;
            const uint32_t src = get_arg_val<uint32_t>(row_base + j);
            indexer::read_score_page(off, bytes, [&](uint32_t source, uint32_t target, uint32_t n) {
                noc_async_read_one_packet(safe_get_noc_addr(src >> 8, src & 255, scores + source), scratch + target, n);
            });
            noc_async_read_barrier();
            forward(row, off, bytes, scratch);
        }
        drain();
    }
#endif
#endif
    while (pairs || masks) drain();
#ifdef BUILD_BLOCKS
    noc_async_atomic_barrier();
#endif
    conn.close();
}
