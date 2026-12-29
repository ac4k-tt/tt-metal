// SPDX-License-Identifier: Apache-2.0
// Two NoCs read alternating 4-tile K blocks into independent rings.
// A wide reader consumes two full output pages with each activation.
#include "api/dataflow/dataflow_api.h"
#include "worker_id.h"
#include "gate_packet.h"
#include "tp_columns.h"
#include "key_slots.h"
#include "weight_halves.h"
#include "api/debug/waypoint.h"
#include "phrase_tiles.h"
#include "live_packet.h"

void kernel_main() {
    constexpr uint32_t tile = engram::ProjectionE::tile, weight_tile = 1088, rows = 4;
    [[maybe_unused]] constexpr uint32_t width_max = 4;
    constexpr uint32_t blocks = 192 / rows / 2;
    constexpr uint32_t T = get_compile_time_arg_val(0);
    static_assert(tile == 2048 || T == 12);
    constexpr uint32_t path = get_compile_time_arg_val(1);
    constexpr uint32_t depth = get_compile_time_arg_val(2);
    static_assert(depth > 0 && depth <= 7);
    constexpr uint32_t wt = 12 + path;
#ifndef ENGRAM_K3TILE
    constexpr uint32_t e = 14 + path, out = 16;
    [[maybe_unused]] constexpr uint32_t e_pages = rows, operand = tile;
#endif
    static constexpr uint32_t gate_xy[80] = {ENGRAM_GATE_XY};
    constexpr uint32_t packed_tile = T <= 16 ? 1024 : tile;
    const uint32_t id = engram::projection();
    const uint32_t w_base = get_common_arg_val<uint32_t>(0);
    const uint32_t rank = get_common_arg_val<uint32_t>(1);
    const uint32_t output_width = engram::Halves::width(id);
    const uint32_t slot = rows * output_width;
#ifndef ENGRAM_K3TILE
    const uint32_t out_pages = output_width;
#endif
    // At a pass boundary the three-entry prefix needs the ordinary
    // guard even when the inner loop can run ahead of compute.
    static_assert(depth == 3);
    const uint32_t ring_base = get_write_ptr(wt);
    const uint32_t spare = id == 24 ? 0 : 4;
#ifdef ENGRAM_WWINDOW
    // Fixed workers keep 7 physical slots per NoC. Reuse W transaction
    // IDs independently of the cached E reads (tags 8 and above). Only
    // the fixed workers cross passes (24 or 12 steps). W tag numbers
    // wrap at every boundary. Worker 24 rotates three E and W slots.
    static_assert(ENGRAM_WWINDOW >= 3 && ENGRAM_WWINDOW <= 6 && 12 % ENGRAM_WWINDOW == 0);
    const uint32_t w_tags = id == 24 ? depth : ENGRAM_WWINDOW;
#else
    constexpr uint32_t w_tags = depth;
#endif
    [[maybe_unused]] const uint32_t issue_spare = spare;
    [[maybe_unused]] const uint32_t bank = id / 3, lane = id % 3;
    [[maybe_unused]] const uint32_t n0 = lane * 4;
    [[maybe_unused]] constexpr uint32_t w_vc = NOC_UNICAST_WRITE_VC, e_vc = NOC_UNICAST_WRITE_VC;
    constexpr uint32_t normal = blocks;
    constexpr uint32_t parity = path;
    [[maybe_unused]] auto phase_for = [&](uint32_t i) {
        uint32_t phase = 2 * i + parity;
        return phase;
    };
    const uint32_t passes = engram::Halves::passes(id);
    const bool cached = passes > 1;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        // Each pass completes a full dot product. No BF16 partial sums.
        const uint32_t start_col = engram::Halves::column(id, pass);
        const uint32_t width = engram::Halves::width(id);
        const bool fetch_e = !pass || !cached;
        // Both paths carry a prefix across the pack boundary. The E
        // producer set was complete before either path started the prefix.
        const bool primed = pass != 0;
#ifdef ENGRAM_K3TILE
        // A CB with two formats has two local pointers and one allocation.
        // Keep the same physical stride on every call. A 16-row operand
        // consumes the first four pages of each eight-page slot.
        static_assert(T == 24);
        auto* active = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ENGRAM_CTRLW));
        if (!pass)
            noc_semaphore_wait_min(active, 1);
        const uint32_t control = *active;
        const bool half_tile = LivePacket<4>{control}.short_operand();
        const uint32_t e = (half_tile ? 21 : 14) + path, out = half_tile ? 23 : 16;
        const uint32_t out_pages = half_tile ? output_width * 2 : output_width;
        const uint32_t e_pages = half_tile ? rows * 2 : rows;
        const uint32_t operand = half_tile ? 1024 : tile;
#endif
        const uint32_t weights = get_write_ptr(wt), activations = get_write_ptr(e);
        const uint32_t source = get_write_ptr(11);
        auto remote = [&](uint32_t arg, uint32_t addr) {
            const uint32_t xy = gate_xy[arg];
            return get_noc_addr(xy & 255, xy >> 8, addr);
        };
        auto block = [&](uint32_t i, [[maybe_unused]] uint32_t next = 0) {
            // Rotated together so readers disperse their L1 requests.
            return engram::Halves::producer(id, i, parity, pass + next);
        };
        using WeightPlan = engram::Halves;
        auto read_w = [&](uint32_t i, uint32_t next = 0) {
            // Keep the same K order as the activation producer, but read the
            // 100-column matrix used by prefill. A ring request can cross a
            // four-row boundary. Recompute the K group for each such tile.
            const uint32_t group = pass + next;
            const uint32_t col = engram::Halves::column(id, group);
            uint32_t skip = 0;
            uint32_t count = rows * width;
            uint32_t target = weights + (i % depth) * slot * weight_tile;
            if (id != 24) {
                const auto part = WeightPlan::seven(group, i);
                if (!part.count)
                    return;
                skip = part.skip;
                count = part.count;
                target = ring_base + part.target * weight_tile;
            }
            noc_async_read_set_trid(1 + i % w_tags);
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t offset = skip + j;
                const uint32_t k = block(i + offset / (rows * width), next) * rows + (offset / width) % rows;
                const uint32_t n = col + offset % width;
                const uint32_t tile = k * 100 + n;
                const auto addr = get_noc_addr_from_bank_id<true>(tile % 8, w_base + (tile / 8) * weight_tile);
                noc_async_read_one_packet(addr, target + j * weight_tile, weight_tile, noc_index, w_vc);
            }
        };
        constexpr uint32_t first_shared = 2;
        [[maybe_unused]] constexpr uint32_t tags = depth;
        constexpr bool independent = false;
        auto read_e = [&](uint32_t i, uint32_t next = 0, [[maybe_unused]] uint32_t pending_e = 1) {
            // For fixed NoC ownership, block(i) has the same parity for
            // every i. No later read needs the other reader's E set.
            constexpr uint32_t release = 5, published = 48;
            if (!(pass + next) && i == 1)
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 + parity)), 1);
            // Pass zero has already observed the complete producer set on this path.
            if (!(pass + next) && i == first_shared)
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(release)), published);
            noc_async_read_set_trid(8 + i % tags);
            const uint32_t dest = cached ? i : i % depth;
            constexpr uint32_t e_stride = tile;
#ifdef ENGRAM_E_XY
            static constexpr uint32_t e_xy[48] = {ENGRAM_E_XY};
            const uint32_t xy = e_xy[block(i, next)];
            const auto src_e = get_noc_addr(xy & 255, xy >> 8, source);
#else
            const auto src_e = remote(block(i, next), source);
#endif
            noc_async_read<rows * tile>(src_e, activations + dest * rows * e_stride, rows * operand, noc_index, e_vc);
        };

        // E is popped before W. Start with the full W ring available.
        if (fetch_e)
            cb_reserve_back(e, (cached ? blocks : depth) * e_pages);
        if (!primed)
            cb_reserve_back(wt, (depth + spare) * slot);
        constexpr uint32_t initial_w = depth;
        // Both DMs sample the same immutable early token. The E token
        // remains the authoritative first-page publication below.
#ifndef ENGRAM_K3TILE
        auto* active = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ENGRAM_CTRLW));
        if (!pass)
            noc_semaphore_wait_min(active, 1);
        const uint32_t control = pass ? 1u : *active;
#endif
        const uint32_t preload = LivePacket<T / 6>{control}.empty() ? 0 : initial_w;
        if (!primed) {
            for (uint32_t i = 0; i < preload; ++i) read_w(i);
        }
        WAYPOINT("SEMR");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(parity)), 1);
        const uint32_t first_token = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(parity));
        if (!pass && LivePacket<T / 6>{first_token}.empty()) {
            // Match the reader's actual tag sequence. In triples the third
            // slot owns no transaction. The compute threads consume no CB
            // pages, and the gate readers use their local zero inboxes.
            for (uint32_t i = 0; i < preload; ++i) {
                noc_async_read_barrier_with_trid(1 + i);
            }
            noc_async_read_set_trid(0);
            return;
        }
        if (!preload)
            for (uint32_t i = 0; i < initial_w; ++i) read_w(i);
        const uint32_t trips = normal;
#ifdef ENGRAM_WWINDOW
        const uint32_t lookahead = independent || !fetch_e ? w_tags : depth;
#else
        constexpr uint32_t lookahead = depth;
#endif
        const uint32_t prefetch_e = initial_w < lookahead ? initial_w : lookahead;
        // Keep all initial W requests outstanding. Release the first
        // E/W pair without waiting for any other E producer's token.
        const uint32_t initial_e = pass ? prefetch_e : 1u;
        if (fetch_e && !primed)
            for (uint32_t i = 0; i < initial_e; ++i) read_e(i);
        static_assert(depth == 3 || depth == 6);
        uint32_t prefix = 0;
        // Each triple covers 3 W slots with two reads. A free first
        // pair is sufficient to launch the first transaction. Include
        // unpushed pass-zero slots when checking the physical boundary.
        // A W pop follows the matching E pop. The cached variant keeps
        // E untouched. The rotating worker has no second pass.
        auto advance = [&](uint32_t remaining) {
            while (prefix < depth) {
                const uint32_t n = remaining + prefix + engram::Halves::reserve(id, prefix);
#ifdef ENGRAM_WWINDOW
                if (remaining + prefix >= w_tags || n > 7)
                    break;
                const uint32_t claim = n;
#else
                if (n > depth)
                    break;
                const uint32_t claim = n + spare;
#endif
                if (remaining) {
                    if (!cb_pages_reservable_at_back(wt, slot * claim))
                        break;
                } else {
                    cb_reserve_back(wt, slot * claim);
                }
                read_w(prefix, 1);
                ++prefix;
            }
        };
        uint32_t issue = independent ? initial_w : initial_e;
        for (uint32_t i = 0; i < trips; ++i) {
            [[maybe_unused]] const bool supply = fetch_e;
            if (id == 24 || engram::Halves::seven(pass, i).count)
                noc_async_read_barrier_with_trid(1 + i % w_tags);
            if (supply)
                noc_async_read_barrier_with_trid(8 + i % tags);
            if (supply)
                cb_push_back(e, e_pages);
            cb_push_back(wt, slot);
            // Each read in flight occupies a slot even before its push. Only
            // block on the consumer if no earlier read remains for us to retire.
            while (issue < trips) {
                const uint32_t in_flight = issue - i - 1;
                // Drain all directly signalled inputs before the global
                // E rendezvous. No outstanding TRID is skipped.
                if (!pass && issue == first_shared && in_flight)
                    break;
#if defined(ENGRAM_WWINDOW)
                const uint32_t span = id == 24 ? 1 : WeightPlan::seven_reserve(pass, issue);
                const uint32_t reserved = in_flight + span;
                if (reserved > 7)
                    break;
                const uint32_t needed = slot * reserved;
#else
                const uint32_t needed = slot * (in_flight + 1 + issue_spare);
#endif
                if (in_flight == lookahead)
                    break;
                if (in_flight == 0) {
                    cb_reserve_back(wt, needed);
                } else if (!cb_pages_reservable_at_back(wt, needed)) {
                    break;
                }
                if (issue >= initial_w)
                    read_w(issue);
                if (fetch_e && !independent)
                    read_e(issue, 0, in_flight + 1);
                ++issue;
            }
            // Do not wait on a slot while earlier inputs still have to
            // be retired. At this point all old TRIDs in the free prefix
            // have already been drained, including the preceding E reads.
            if (i + w_tags > trips && i + 1 < trips && pass + 1 < passes && issue == trips)
                advance(trips - i - 1);
        }
        noc_async_read_set_trid(0);
        if (pass + 1 < passes) {
            advance(0);
            noc_async_read_set_trid(0);
        }
        if constexpr (path == 0) {
            WAYPOINT("KVDO");
            cb_wait_front(out, out_pages);
            // One 128-column packet can straddle multiple workers. Publish
            // exactly the number of complete tiles contributed by each.
            const uint32_t data = get_read_ptr(out);
            // The gate's CB0 directly follows grid-wide CB11. Both
            // sizes are multiples of the allocator alignment.
            const uint32_t inbox = source + engram::ProjectionE::bytes;
            // Only the first NoC-0 E producer owns semaphore 0.
            const LivePacket<T / 6> layout{*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0))};
            const bool small = layout.compact();
            const uint32_t column_bytes = layout.column_bytes();
            const uint32_t compact_slot = inbox + 3 * engram::inbox_tiles * packed_tile + 40960;
            auto gate = [&](uint32_t block_id) { return block_id % 40 + (block_id >= 80 ? 40 : 0); };
            // The empty group consumes a locally cleared KV inbox. No
            // contribution counter or compact staging slot has a reader.
            const uint32_t delivered = layout.empty() ? 0 : width;
            for (uint32_t col = 0; col < delivered;) {
                const uint32_t n = start_col + col;
                if (n >= 100)
                    break;
                const uint32_t count = (4 - n % 4 < width - col) ? 4 - n % 4 : width - col;
                const uint32_t b = engram::logical_block(rank, n / 4);
                const uint32_t stream = b / 40, local = stream >= 2 ? stream - 2 : stream;
                const uint32_t offset = inbox + (engram::inbox_tiles * local + n % 4) * packed_tile;
#ifdef ENGRAM_K3TILE
                if (half_tile && layout.mask() == 15) {
                    // Every 16-row tile already has both faces in link
                    // order. Adjacent tiles for one destination coalesce.
                    const uint32_t dst = compact_slot + (4 * local + n % 4) * 1024;
                    noc_async_write<4096>(data + col * 1024, remote(gate(b), dst), count * 1024);
                } else
#endif
                    for (uint32_t k = 0; k < count; ++k) {
                        if (small) {
                            const uint32_t dst = compact_slot + (4 * local + (n + k) % 4) * column_bytes;
                            const uint32_t src = data + (col + k) * operand;
#ifdef ENGRAM_K3TILE
                            layout.pieces<true, true>([&](uint32_t face, uint32_t encoded, uint32_t bytes) {
#else
                        layout.pieces([&](uint32_t face, uint32_t encoded, uint32_t bytes) {
#endif
                                noc_async_write<1088>(src + face, remote(gate(b), dst + encoded), bytes);
                            });
                            continue;
                        }
                        // Three occupied tiles have exactly six unused face
                        // tails. Place the live parts of tile 3 there. All
                        // writers (even across a worker split) are disjoint.
                        using Packet = engram::DensePacket<packed_tile>;
                        constexpr uint32_t unit = Packet::unit, left = Packet::left;
                        const uint32_t src = data + (col + k) * tile;
                        if ((n + k) % 4 != 3) {
                            const uint32_t dst = offset + k * packed_tile;
                            noc_async_write<left * unit>(src, remote(gate(b), dst), left * unit);
                            noc_async_write<(6 - left) * unit>(
                                src + (left + 1) * unit, remote(gate(b), dst + (left + 1) * unit), (6 - left) * unit);
                        } else {
                            const uint32_t base = inbox + engram::inbox_tiles * local * packed_tile;
#pragma GCC unroll 6
                            for (uint32_t f = 0; f < 6; ++f) {
                                noc_async_write<unit>(
                                    src + Packet::source(f) * unit,
                                    remote(gate(b), base + Packet::gap(f) * unit),
                                    unit);
                            }
                        }
                    }
                noc_async_write_barrier();
                noc_semaphore_inc(remote(gate(b), get_semaphore(7)), count);
                col += count;
            }
            noc_async_atomic_barrier();
            cb_pop_front(out, out_pages);
        }
    }
}
