// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "transport.h"

// One horizontal branch on each side of the source and one vertical
// branch per remaining direction. Vertical branches carry both horizontal
// extents and deliver on the other rows only. Bypass source RX. Keep an
// opened direct route for each peer for owner-only traffic and fallback.
struct Fanout {
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    Header headers[4];
    uint32_t output_masks[4];
    uint32_t branches = 0;
    uint32_t injections = 0;
    template <typename Connections>
    inline void prepare(Connections& conn, uint32_t directions, uint32_t extents) {
        // Bits 0..4 in an action mirror the eth_chan_directions tags.
        for (uint32_t dir = 0; dir < 4; ++dir) {
            uint32_t range = (extents >> (8 * dir)) & 255u;
            if (!range)
                continue;
            auto* header = PacketHeaderPool::allocate_header();
            const uint32_t e = dir == 1 ? 0 : extents & 255u;
            const uint32_t w = dir == 0 ? 0 : (extents >> 8) & 255u;
            const uint32_t act = tt::tt_fabric::fabric_set_2d_mcast_route(
                header, conn.my_chip_id, conn.my_mesh_id, e, w, dir == 2 ? range : 0, dir == 3 ? range : 0);
            uint32_t outputs = act & 0x1fu, mask = 0;
            for (uint32_t i = 0; i < directions; ++i) {
                const uint32_t tag = conn.get_tag(i);
                if (tag < 5 && (outputs & (1u << tag))) {
                    mask |= 1u << i;
                    outputs &= ~(1u << tag);
                    ++injections;
                }
            }
            if (!mask || outputs) {
                // Decide before submitting any part of the collective.
                branches = 0;
                injections = 0;
                return;
            }
            headers[branches] = header;
            output_masks[branches++] = mask;
        }
    }

    template <typename Connections>
    inline void send(Connections& conn, uint32_t source, uint32_t bytes, uint64_t dest, uint64_t signal) {
        for (uint32_t j = 0; j < branches; ++j) {
            auto* header = headers[j];
            if (bytes)
                header->to_noc_fused_unicast_write_atomic_inc({dest, signal, 1u, true}, bytes);
            else
                header->to_noc_unicast_atomic_inc({signal, 1u});
            for (uint32_t i = 0, mask = output_masks[j]; mask; ++i, mask >>= 1) {
                if (!(mask & 1))
                    continue;
                auto& sender = conn.get(i).sender;
                sender.wait_for_empty_write_slot();
                if (bytes)
                    sender.send_payload_without_header_non_blocking_from_address(source, bytes);
                sender.send_payload_flush_non_blocking_from_address(
                    reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
            }
        }
        // Distinct headers can be posted concurrently, but all uses of this
        // row must have left local memory before the next command mutates them.
        noc_async_writes_flushed();
    }
};
