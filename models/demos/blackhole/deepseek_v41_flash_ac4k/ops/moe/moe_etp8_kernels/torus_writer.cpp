// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    namespace fab = tt::tt_fabric;
    constexpr uint32_t packet_pages = get_compile_time_arg_val(0);
    constexpr uint32_t packed = get_tile_size(0);
    const uint32_t credit_addr = get_arg_val<uint32_t>(0);
    const uint16_t chip = get_arg_val<uint32_t>(1), mesh = get_arg_val<uint32_t>(2);
    const uint32_t mirror_x = get_arg_val<uint32_t>(3), mirror_y = get_arg_val<uint32_t>(4);
#ifdef ETP_RELEASES
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(14)), ETP_RELEASES);
#elif defined(ETP_WAIT_TAIL)
    // Reopen VC0 only after all EP senders have closed and the first packet is in L1.
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
#endif
    size_t cursor = 10;
    auto conn = fab::RoutingPlaneConnectionManager::build_from_args<
        fab::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = conn.get(0).sender;
    auto* packet = PacketHeaderPool::allocate_header();
    fab::fabric_set_unicast_route(packet, chip, mesh);
    auto send_header = [&] {
        sender.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(packet), sizeof(PACKET_HEADER_TYPE));
    };
    // After peer startup all three distinct inboxes and arrival semaphores are
    // live until the end of this collective. Only startup needs a credit.
    packet->to_noc_unicast_atomic_inc({safe_get_noc_addr(mirror_x, mirror_y, credit_addr, 0), 1u});
    sender.wait_for_empty_write_slot();
    send_header();
    auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    noc_semaphore_wait(credit, 1);
    noc_semaphore_set(credit, 0);
    auto* input_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    for (uint32_t stage = 0; stage < 3; ++stage) {
        const uint32_t tiles = get_arg_val<uint32_t>(5 + stage);
        const uint32_t local = stage, remote = stage + 3;
        const uint32_t src = get_read_ptr(local);
        const uint32_t dest = get_write_ptr(remote);
        const uint32_t arrival_addr = get_semaphore(stage);
        // Put the partial packet first. The stripe uses the same bytes and packet count,
        // and its leading pages can enter the next reduction round earlier.
        const uint32_t first_packet = 1 + (tiles - 1) % packet_pages;
        for (uint32_t packet_index = 0, offset = 0; offset < tiles; ++packet_index) {
            const uint32_t pages = packet_index == 0 ? first_packet : packet_pages;
            if (stage == 0) {
                noc_semaphore_wait_min(input_ready, offset + pages);
            } else {
                cb_reserve_back(local, pages);
                auto* handoff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(stage + 2));
                noc_semaphore_wait_min(handoff, 1 + packet_index);
                cb_push_back(local, pages);
            }
            const uint32_t bytes = packed * pages;
            const auto addr = safe_get_noc_addr(mirror_x, mirror_y, dest + offset * packed, 0);
            const auto ready = safe_get_noc_addr(mirror_x, mirror_y, arrival_addr, 0);
            packet->to_noc_fused_unicast_write_atomic_inc({addr, ready, 1u, true}, bytes);
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(src + offset * packed, bytes);
            send_header();
            offset += pages;
        }
    }
    noc_async_atomic_barrier();
    conn.close();

#if !defined(MOE_WINDOW_ARG) && !defined(TWO_WINDOWS)
    // The sender can fill the lower faces while the reader drains the upper
    // faces. Each writes a disjoint 1 KiB range of the same 2 KiB DRAM tile.
    constexpr auto out_spec = TensorAccessorArgs<1>();
    auto output = TensorAccessor(out_spec, get_arg_val<uint32_t>(8), 2 * packed);
    const uint32_t first_output = get_arg_val<uint32_t>(9);
    const uint32_t output_tiles = get_arg_val<uint32_t>(7);
    cb_wait_front(9, 1);
    const uint32_t zero = get_read_ptr(9);
    for (uint32_t i = 0; i < output_tiles; ++i) {
        noc_async_write(zero, output.get_noc_addr(first_output + i) + packed, packed);
    }
    noc_async_write_barrier();
    cb_pop_front(9, 1);
#endif
}
