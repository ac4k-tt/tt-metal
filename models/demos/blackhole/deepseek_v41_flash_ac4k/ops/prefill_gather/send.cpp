// SPDX-License-Identifier: Apache-2.0
#include "broadcast.hpp"
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_send.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace tp_weights;

void kernel_main() {
    namespace fab = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fab::RoutingPlaneConnectionManager;
    const uint32_t rank = get_arg_val<uint32_t>(0), port = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2);
    const uint32_t fence = get_semaphore(0);
    auto local = [](uint32_t index, uint32_t at) {
        const uint32_t xy = get_common_arg_val<uint32_t>(index);
        return get_noc_addr(xy & 255, xy >> 8, at);
    };
    size_t cursor = 5;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    auto header_addr = [&](uint32_t i) { return base() + headers + 128 * (i % send_batch); };
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(header_addr(i)); };
    for (uint32_t i = 0; i < send_batch; ++i) {
        fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4));
    }
    for (uint32_t i = 0; i < pages; ++i) {
        *ptr(base() + 32 * i) = 0;
    }
    noc_semaphore_inc(local(0, fence), 1);
    if (port == 0) {
        wait(fence, workers + ports);
        for (uint32_t i = 1; i < ports; ++i) {
            noc_semaphore_inc(local(i, fence), 1);
        }
    } else {
        wait(fence);
    }
    *ptr(get_semaphore(1)) = 1;
    // Each edge is its own inverse. The same port serves the reverse direction.
    header(0)->to_noc_unicast_atomic_inc({addr(port, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(header_addr(0), sizeof(PACKET_HEADER_TYPE));
    wait(credit);
    noc_semaphore_inc(local(port, credit), 0xffffffffu);

    PacketSender<2, 1, bytes> out;
    uint32_t seq = 0;
    for (uint32_t step = 0; step < 3; ++step) {
        const uint32_t peer = source(rank, port / 2, step);
        for (uint32_t p = first(port, step); p < pages; p += stride(step)) {
            const uint32_t target = ports + p % workers;
            const uint32_t j = p / workers;
            header(seq)->to_noc_fused_unicast_write_atomic_inc(
                {addr(target, buf(j, peer)), addr(target, arrived(j, peer)), 1u, true}, bytes);
            out.send(sender, header_addr(seq++));
        }
    }
    out.flush();
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
