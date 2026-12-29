// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "block_control.h"

constexpr uint32_t peer_base = 10;
constexpr uint32_t row_base = peer_base + 8 * 3;

#ifdef BLOCK_PACKETS
template <typename Sender>
inline void post_block_packet(Sender& sender, uint32_t src, uint32_t bytes) {
    static_assert(sizeof(PACKET_HEADER_TYPE) <= kBlockPrefix && sizeof(PACKET_HEADER_TYPE) % L1_ALIGNMENT == 0);
    sender.wait_for_empty_write_slot();
    // One NoC write per fabric slot. The stream consumer flushes
    // the immutable pages before returning their CB credits.
    sender.send_payload_flush_non_blocking_from_address(
        src - sizeof(PACKET_HEADER_TYPE), sizeof(PACKET_HEADER_TYPE) + bytes);
}
#endif

template <bool contiguous = false, typename Connections>
inline void send_or_copy(
    Connections& conn,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr,
    uint32_t rank,
    uint32_t peer,
    uint32_t src,
    uint32_t bytes,
    uint64_t remote,
    uint64_t signal) {
    if (peer == rank) {
        // Link writers run on NoC 1. The fabric destinations use NoC 0,
        // so convert once for the same-chip leg.
        auto convert = [](uint64_t addr) {
            const auto parts = get_noc_address_components(addr);
            return safe_get_noc_addr(parts.first.x, parts.first.y, parts.second);
        };
        if (bytes) {
            noc_async_write_one_packet(src, convert(remote), bytes);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(convert(signal), 1);
        return;
    }
    if constexpr (contiguous) {
        static_assert(
            !contiguous ||
            (sizeof(PACKET_HEADER_TYPE) <= kBlockPrefix && sizeof(PACKET_HEADER_TYPE) % L1_ALIGNMENT == 0));
        hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(src - sizeof(PACKET_HEADER_TYPE));
    }
    const uint32_t b = peer_base + peer * 3;
    auto& sender = conn.get(get_arg_val<uint32_t>(b + 2)).sender;
    {
        tt::tt_fabric::fabric_set_unicast_route(hdr, get_arg_val<uint32_t>(b), get_arg_val<uint32_t>(b + 1));
    }
    if (bytes) {
        hdr->to_noc_fused_unicast_write_atomic_inc({remote, signal, 1u, true}, bytes);
    } else {
        hdr->to_noc_unicast_atomic_inc({signal, 1u});
    }
#ifdef BLOCK_PACKETS
    if constexpr (contiguous)
        post_block_packet(sender, src, bytes);
    else
#endif
    {
        sender.wait_for_empty_write_slot();
        if (bytes)
            sender.send_payload_without_header_non_blocking_from_address(src, bytes);
        sender.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    }
}

inline uint64_t remote_address(uint32_t xy, uint32_t addr) { return safe_get_noc_addr(xy >> 8, xy & 255, addr, 0); }
