// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    constexpr uint32_t lane_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(1);
    static_assert(packet_tiles > 0);
    static_assert(std::is_base_of_v<tt::tt_fabric::HybridMeshPacketHeader, PACKET_HEADER_TYPE>);
    constexpr auto output_args = TensorAccessorArgs<2>();
    constexpr uint32_t tile_bytes = 32 * 32 * sizeof(uint16_t);
    constexpr uint32_t inbox_id = 4;
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(0));
    const uint32_t lane_offset = get_arg_val<uint32_t>(1);
    const uint32_t rank = get_arg_val<uint32_t>(2);
    const uint32_t arrival_addr = get_semaphore(get_arg_val<uint32_t>(3));
    auto* arrival = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    constexpr uint32_t credit_args = 4;  // GlobalSemaphore L1 address for each stage
#ifdef ETP8_ALL_GATHER
    constexpr uint32_t stages = 6;
#else
    constexpr uint32_t stages = 3;
#endif
    constexpr uint32_t peer_args = credit_args + stages;  // Three (chip, mesh, connection slot, mirror worker X, Y)
    constexpr uint32_t num_connections_arg = peer_args + 3 * 5;
    const uint32_t num_connections = get_arg_val<uint32_t>(num_connections_arg);
    size_t fabric_args = num_connections_arg + 1;
    auto connections = tt::tt_fabric::RoutingPlaneConnectionManager::build_from_args<
        tt::tt_fabric::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION>(fabric_args, num_connections);

    Noc noc;
    CircularBuffer inbox(inbox_id);
    auto* packet = PacketHeaderPool::allocate_header();
    CircularBuffer result(3);
    // The reduction releases the input CB before publishing its final shard.
    // Reuse that entire per-lane input area for the three reverse exchanges.
    const uint32_t gathered = get_read_ptr(0);
    for (uint32_t stage = 0; stage < stages; ++stage) {
        const bool gather = stage >= 3;
        const uint32_t peer_stage = gather ? 5 - stage : stage;
        const uint32_t args = peer_args + 5 * peer_stage;
        const uint16_t chip = get_arg_val<uint32_t>(args);
        const uint16_t mesh = get_arg_val<uint32_t>(args + 1);
        auto& sender = connections.get(get_arg_val<uint32_t>(args + 2)).sender;
        const uint8_t peer_x = get_arg_val<uint32_t>(args + 3);
        const uint8_t peer_y = get_arg_val<uint32_t>(args + 4);
        const uint32_t credit_addr = get_arg_val<uint32_t>(credit_args + stage);
        auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
        const uint32_t tiles = (4 >> peer_stage) * lane_tiles;
        CircularBuffer local(peer_stage);
        if (!gather) {
            inbox.reserve_back(tiles);
        } else if (stage == 3) {
            result.wait_front(lane_tiles);
            noc_async_read(
                get_noc_addr(result.get_read_ptr()), gathered + rank * lane_tiles * tile_bytes, lane_tiles * tile_bytes);
            noc_async_read_barrier();
        }

        // Each sender can have at most one credit outstanding with this peer for this stage.
        // Credits are mesh-wide allocations: an early peer can advertise before this program
        // starts here. An arrival is program-local and cannot precede the advertised credit.
        tt::tt_fabric::fabric_set_unicast_route(packet, chip, mesh);
        packet->to_noc_unicast_atomic_inc({safe_get_noc_addr(peer_x, peer_y, credit_addr, 0), 1u});
        sender.wait_for_empty_write_slot();
        sender.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(packet), sizeof(PACKET_HEADER_TYPE));
        noc_semaphore_wait(credit, 1);
        noc_semaphore_set(credit, 0);

        // The peer can now write the reserved inbox while our producer is filling local.
        uint32_t send_base;
        uint32_t inbox_base;
        if (gather) {
            // This interval has the same offset in every rank's landing area.
            const uint32_t first_rank = rank & ~((1u << (stage - 3)) - 1);
            send_base = gathered + first_rank * lane_tiles * tile_bytes;
            inbox_base = send_base;
        } else {
            local.wait_front(2 * tiles);
            const uint32_t send_half = 1u - ((rank >> (2 - stage)) & 1u);
            send_base = local.get_read_ptr() + send_half * tiles * tile_bytes;
            inbox_base = inbox.get_write_ptr();
        }
        const uint64_t peer_arrival = safe_get_noc_addr(peer_x, peer_y, arrival_addr, 0);
        for (uint32_t i = 0; i < tiles; i += packet_tiles) {
            const uint32_t n = std::min(packet_tiles, tiles - i);
            const uint32_t bytes = n * tile_bytes;
            const uint64_t dest = safe_get_noc_addr(peer_x, peer_y, inbox_base + i * tile_bytes, 0);
            if (i + n == tiles) {
                // A flush-before-increment orders all earlier writes on this fabric lane.
                packet->to_noc_fused_unicast_write_atomic_inc({dest, peer_arrival, 1u, true}, bytes);
            } else {
                packet->to_noc_unicast_write({dest}, bytes);
            }
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(send_base + i * tile_bytes, bytes);
            sender.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(packet), sizeof(PACKET_HEADER_TYPE));
        }
        noc_semaphore_wait(arrival, 1);
        noc_semaphore_set(arrival, 0);
        if (!gather) {
            inbox.push_back(tiles);
        }
        // The next inbox reservation protects any slots that compute still consumes.
    }

#ifdef ETP8_ALL_GATHER
    constexpr uint32_t owners = 8;
    const uint32_t base = gathered;
#else
    constexpr uint32_t owners = 1;
    result.wait_front(lane_tiles);
    const uint32_t base = result.get_read_ptr();
#endif
    for (uint32_t owner = 0; owner < owners; ++owner) {
        for (uint32_t i = 0; i < lane_tiles; ++i) {
            const uint32_t src = base + (owner * lane_tiles + i) * tile_bytes;
            const uint32_t page = owner * 20 + lane_offset + i;
            noc.async_write(CoreLocalMem<uint32_t>(src), output, tile_bytes, {}, {.page_id = page}, {});
        }
    }
    noc.async_write_barrier();
    result.pop_front(lane_tiles);
    connections.close();
}
