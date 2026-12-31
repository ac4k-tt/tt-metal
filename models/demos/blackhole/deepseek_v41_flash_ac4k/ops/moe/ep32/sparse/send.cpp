// SPDX-License-Identifier: Apache-2.0
#include "return.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    using namespace route_back;
    namespace fabric = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fabric::RoutingPlaneConnectionManager;
    const uint32_t p = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2), mesh_id = get_arg_val<uint32_t>(3);
    const uint32_t ndest = get_arg_val<uint32_t>(5);
    size_t cursor = 6 + ndest;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& tx = connection.get(0).sender;
    const uint32_t buffer = get_write_ptr(headers);
    auto at = [&](uint32_t i) { return buffer + i * 128; };
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(at(i)); };
    auto barrier = [&](uint32_t flag, uint32_t count, uint32_t ack) {
        if (!p) {
            wait(get_semaphore(flag), count);
            for (uint32_t j = 1; j < ports; j++) {
                signal(j, ack);
            }
        } else {
            wait(get_semaphore(ack));
        }
    };
#ifndef PANEL_EXCHANGE
    for (uint32_t w = 0; w < workers; ++w) {
        *ptr(ready(w)) = 0;
    }
    *ptr(get_semaphore(armed_load)) = 1;
#endif
    signal(0, armed);
    barrier(armed, ports + workers, start);
#ifndef PANEL_EXCHANGE
    if (!p) {
        for (uint32_t w = 0; w < workers; ++w) {
            noc_semaphore_inc(lane(w, get_semaphore(writable)), 1);
        }
    }
#endif
    // One dedicated persistent credit per remote rank. An early next
    // program cannot satisfy a different rank's readiness condition.
    if (!(p & 1)) {
        for (uint32_t j = 0; j < ndest; ++j) {
            auto h = header(j);
            fabric::fabric_set_unicast_route(h, get_arg_val<uint32_t>(6 + j) >> 8, mesh_id);
            h->to_noc_unicast_atomic_inc({lane(rank, credit), 1u});
            tx.wait_for_empty_write_slot();
            tx.send_payload_flush_blocking_from_address(at(j), sizeof(PACKET_HEADER_TYPE));
        }
    }
    barrier(peers, 31, release);
    const uint32_t base = get_write_ptr(inbox);
    while (true) {
        cb_wait_front(orders, 1);
        cb_wait_front(staging, bundle * part);
        const auto* batch = ptr(get_read_ptr(orders));
        const uint32_t size = batch[0];
        const uint32_t buf = get_read_ptr(staging);
        for (uint32_t n = 0; n < size; n++) {
            const auto* command = batch + 1 + 3 * n;
            const uint32_t dest = command[0], row = command[1], order = command[2];
            const uint32_t owner = row % reducers;
            const uint32_t remote = base + (row / reducers * choices + order) * part * tile;
            const auto event = lane(owner, get_semaphore(received));
            for (uint32_t c = 0; c < halves; ++c) {
                const uint32_t id = n * halves + c;
                const auto target = lane(owner, remote + c * packet);
                auto h = header(id);
                fabric::fabric_set_unicast_route(h, dest, mesh_id);
                h->to_noc_fused_unicast_write_atomic_inc({target, event, 1u, true}, packet);
                tx.wait_for_empty_write_slot();
                tx.send_current_slot_non_blocking(buf + id * packet, packet, at(id));
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(staging, bundle * part);
        cb_pop_front(orders, 1);
        if (size < bundle) {
            break;
        }
    }
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
