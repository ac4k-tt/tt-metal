// SPDX-License-Identifier: Apache-2.0
#include "marks.hpp"
#include "packets.hpp"
#include "payload.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {
// Keep route construction out of the packet issue loop even if the
// compiler outlines the large header-building lambda.
template <bool Returning, bool Prepare>
struct PacketPhase {
    static constexpr bool returning = Returning;
    static constexpr bool prepare = Prepare;
};
constexpr PacketPhase<false, true> build_partial{};
constexpr PacketPhase<true, true> build_return{};
constexpr PacketPhase<false, false> send_partial{};
constexpr PacketPhase<true, false> send_return{};
}  // namespace

void kernel_main() {
    [[maybe_unused]] constexpr uint32_t bytes = 2 * get_compile_time_arg_val(0);
    [[maybe_unused]] constexpr uint32_t payload = tp8::payload(bytes / 2);
    constexpr bool pipeline = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t delay = get_compile_time_arg_val(2);
    [[maybe_unused]] constexpr bool notify_owner = get_compile_time_arg_val(3);
    [[maybe_unused]] constexpr bool mcast = get_compile_time_arg_val(4);
    const uint32_t rank = get_arg_val<uint32_t>(0), peers = get_arg_val<uint32_t>(1);
    const tp8::Group group{get_arg_val<uint32_t>(6)};
    constexpr uint32_t stride = tp8::pair_inputs ? 9 : 8;
    [[maybe_unused]] uint32_t middle_peers = 0;
    static_assert(!tp8::pair_inputs || tp8::pair_middle);
    record_clock(11);
    namespace fab = tt::tt_fabric;
    size_t cursor = 7 + peers * stride;
    const auto direction = get_arg_val<uint32_t>(cursor);
    const auto hops = tp8::return_span(direction);
    auto connection = fab::RoutingPlaneConnectionManager::build_from_args<
        fab::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    // Only the NoC write command changes across blocks. Precompute a
    // distinct route per peer so changing destinations never rewrites the
    // routing fields of the preceding packet.
    PacketHeaderPool::reset();
    static_assert(NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType >= 5);
    auto* headers = PacketHeaderPool::allocate_header(peers + mcast);
    for (uint32_t d = 0; d < peers; ++d) {
        const uint32_t base = 7 + d * stride;
        fab::fabric_set_unicast_route(headers + d, get_arg_val<uint32_t>(base + 1), get_arg_val<uint32_t>(base + 2));
    }
    if constexpr (mcast) {
        // The horizontal branches cover three chips. N or S goes to
        // the opposite row, then branches in X to reach all four columns.
        // Each branch is injected once, through its own first-hop sender.
        fab::fabric_set_mcast_route(
            headers + peers, rank, get_arg_val<uint32_t>(9), hops.east, hops.west, hops.north, hops.south);
    }
    record_clock(12);
    [[maybe_unused]] constexpr uint32_t live = payload;
    const auto packet = [&](uint32_t k, auto phase, [[maybe_unused]] uint32_t peer = 4) {
        constexpr bool returning = decltype(phase)::returning;
        constexpr bool prepare = decltype(phase)::prepare;
        const uint32_t span = group.span(returning, k);
        const uint32_t count = (returning ? tp8::pair_middle : tp8::pair_inputs) ? 2 : span;
        const uint32_t pos = group.route_position(returning, k);
        const uint32_t from = get_read_ptr(3);
        const uint32_t src = returning ? get_write_ptr(4) + group.return_start(k) * payload : from;
        const uint32_t target = get_arg_val<uint32_t>(2 + returning);
        const uint32_t counter = get_arg_val<uint32_t>(4 + returning);
        const uint32_t packets_on_link = (returning && mcast) ? 1 : peers;
        for (uint32_t d = peer < 4 ? peer : 0; d < (peer < 4 ? peer + 1 : packets_on_link); ++d) {
            if (tp8::pair_inputs && !returning && span == 1 && !(middle_peers & (1u << d)))
                continue;
            const uint32_t base = 7 + d * stride;
            const uint32_t source = src + (returning ? 0 : d * count * payload);
            const uint32_t coord = get_arg_val<uint32_t>(base + 3 + pos);
            const uint32_t xy = coord;
            const uint32_t input = rank;
            const uint32_t slot = target + (returning ? rank : input) * bytes;
            const auto addr = safe_get_noc_addr(xy & 255, xy >> 8, slot, 0);
            const auto sem = safe_get_noc_addr(xy & 255, xy >> 8, counter, 0);
            auto* header = headers + (returning && mcast ? peers : d);
            // Exactly one returning packet per owner and reducer. The flush
            // keeps its payload visible before publishing that owner's bit.
            const uint32_t inc = (notify_owner && returning) ? (1u << rank) : 1u;
            if (count == 2) {
                // Both reducer writes are part of one packet. The remote
                // EDM flushes both before incrementing the first counter.
                const uint32_t next = get_arg_val<uint32_t>(base + 4 + pos) & 0xffffu;
                const auto other = safe_get_noc_addr(next & 255, next >> 8, slot, 0);
                header->to_noc_fused_unicast_scatter_write_atomic_inc(
                    {{addr, other}, sem, {static_cast<uint16_t>(live)}, static_cast<uint16_t>(inc), true},
                    count * live);
            } else {
                header->to_noc_fused_unicast_write_atomic_inc({addr, sem, inc, true}, payload);
            }
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(source, count * payload);
            sender.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
        }
        if constexpr (prepare)
            return;
        record_clock((returning ? 18 : 13) + k);
        if (span == 2)
            record_clock((returning ? 19 : 14) + k);
    };
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const auto ready_mask = [=] { return *ready; };
    const uint32_t expected = group.return_all(rank);
    uint32_t sent = 0;
    const auto drain = [&] {
        invalidate_l1_cache();
        uint32_t pending = ready_mask() & expected & ~sent;
        for (uint32_t k = 0; k < 5 && pending; k += group.span(true, k)) {
            const uint32_t mask = group.return_mask(k);
            if ((pending & mask) == mask) {
                packet(k, send_return);
                sent |= mask;
                pending &= ~mask;
            }
        }
    };
    for (uint32_t k = 0; k < 5; k += group.span(false, k)) {
        const uint32_t pages = 2 * peers * group.span(false, k);
        cb_wait_front(3, pages);
        if constexpr (delay != 0) {
            if (rank == 0 && group.link == 1 && k + group.span(false, k) == 5) {
                const uint32_t start = static_cast<uint32_t>(get_timestamp());
                while (static_cast<uint32_t>(get_timestamp()) - start < delay) {
                }
            }
        }
        packet(k, send_partial);
        cb_pop_front(3, pages);
        if constexpr (pipeline) {
            drain();
        }
    }
    if constexpr (!pipeline) {
        noc_semaphore_wait(ready, expected);
    }
    while (sent != expected) {
        drain();
    }
    connection.close();
    record_clock(23);
}
