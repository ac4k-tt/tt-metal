// SPDX-License-Identifier: Apache-2.0
#include "mesh_scatter.hpp"
#include "packet_send.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace scatter32;

void kernel_main() {
    namespace fab = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fab::RoutingPlaneConnectionManager;
    const uint32_t port = get_arg_val<uint32_t>(0), credit = get_arg_val<uint32_t>(1);
    const uint32_t commands = get_arg_val<uint32_t>(4);
    size_t cursor = 5 + commands;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    const uint32_t headers = base() + 24576;
    constexpr uint32_t headers_live = send_batch > 2 ? send_batch : 2;
    constexpr uint32_t header_stride = 128;
    auto header_addr = [&](uint32_t i) { return headers + header_stride * (i % headers_live); };
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(header_addr(i)); };
    for (uint32_t i = 0; i < headers_live; ++i) {
        fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    }
    for (uint32_t i = 0; i < rows * 32; ++i) {
        words(base())[i] = 0;
    }
    const uint32_t fence = get_semaphore(0);
    noc_semaphore_inc(addr(0, fence), 1);
    if (!port) {
        wait(fence, ports + planners + workers);
        for (uint32_t i = 1; i < ports; ++i) {
            noc_semaphore_inc(addr(i, fence), 1);
        }
    } else {
        wait(fence);
    }
    // The next chip's reverse port releases our forward sends. The same
    // semaphore is kept alive for the full lifetime of the captured graph.
    *words(get_semaphore(3)) = 1;
    header(0)->to_noc_unicast_atomic_inc({addr(port ^ 2, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(headers, sizeof(PACKET_HEADER_TYPE));
    wait(credit);
    noc_semaphore_inc(addr(port, credit), 0xffffffffu, 0);

    uint32_t seq = 0;
    PacketSender<2, 1, packet> out;
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = live_rows(base() + 32768);
#endif
    for (uint32_t step = 0; step < commands; ++step) {
        const uint32_t code = get_arg_val<uint32_t>(step + 5);
        const uint32_t to = (code >> 8) & 31;
        for (uint32_t p = code & 7; p < rows; p += 8) {
#ifdef PREFILL_LENGTH_WORD
            if (!live_packet(valid, (code >> 3) & 31, p)) continue;
#endif
            const uint32_t w = p % workers, j = p / workers;
            const uint32_t target = to * slots + j;
            header(seq)->to_noc_fused_unicast_write_atomic_inc(
                {worker(w, local(target)), worker(w, arrival(target)), 1u, true}, packet);
            out.send(sender, header_addr(seq));
            ++seq;
        }
    }
    out.flush();
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
