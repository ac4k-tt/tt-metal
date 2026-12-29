// SPDX-License-Identifier: Apache-2.0
// One fixed one-hop connection per cube edge, held across all five rounds.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {
using Words = volatile tt_l1_ptr uint32_t*;
inline void wait(uint32_t address, uint32_t value) { noc_semaphore_wait_min(reinterpret_cast<Words>(address), value); }
}  // namespace

void kernel_main() {
    namespace fab = tt::tt_fabric;
    constexpr uint32_t users = get_compile_time_arg_val(0);
    const uint32_t port = get_arg_val<uint32_t>(0), destination = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2), next = get_arg_val<uint32_t>(3);
    const uint32_t bytes = (users * 16) << port;
    const uint32_t hdr = get_write_ptr(0);
    auto address = [&](uint32_t xy, uint32_t ptr) { return safe_get_noc_addr(xy & 0xffffu, xy >> 16, ptr, 0); };
    size_t cursor = 7;
    using Manager = fab::RoutingPlaneConnectionManager;
    auto conn = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = conn.get(0).sender;
    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr);
    fab::fabric_set_unicast_route(header, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
    // Signal the peer only after its receive mailbox and launch semaphores
    // are safe to use. Global credits survive the program boundary.
    header->to_noc_unicast_atomic_inc({address(destination, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(hdr, sizeof(PACKET_HEADER_TYPE));
    wait(credit, 1);
    noc_semaphore_inc(address(get_arg_val<uint32_t>(6), credit), 0xffffffffu, 0);
    noc_async_atomic_barrier();
    // Each stage owns a disjoint mailbox. A faster peer must never
    // overwrite the preceding winner before this lane has forwarded it.
    for (uint32_t step = 1; step <= 5; ++step) {
        const uint32_t pairs = hdr + 512 * step;
        wait(get_semaphore(0), step);
        header->to_noc_fused_unicast_write_atomic_inc(
            {address(destination, pairs + bytes), address(destination, get_semaphore(1)), 1u, true}, bytes);
        sender.wait_for_empty_write_slot();
        sender.send_current_slot_non_blocking(pairs, bytes, hdr);
        noc_async_writes_flushed();
        wait(get_semaphore(1), step);
        noc_async_write(pairs, address(next, port == 2 ? hdr + 2048 : pairs), 2 * bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(address(next, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    }
    conn.close();
}
