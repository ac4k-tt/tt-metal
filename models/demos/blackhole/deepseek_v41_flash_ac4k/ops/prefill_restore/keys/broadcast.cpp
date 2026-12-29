// SPDX-License-Identifier: Apache-2.0
#include "blocks.hpp"
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_send.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace keys;
void kernel_main() {
    namespace fab = tt::tt_fabric;
    using Manager = fab::RoutingPlaneConnectionManager;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    const Plan plan;
    const uint32_t port = plan.w, credit = get_arg_val<uint32_t>(5);
    size_t cursor = 8;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    const auto addr = [&](uint32_t i) { return get_write_ptr(0) + 16384 + (i % 4) * 128; };
    const auto hdr = [&](uint32_t i) { return reinterpret_cast<Header>(addr(i)); };
    for (uint32_t i = 0; i < 4; ++i) {
        fab::fabric_set_unicast_route(hdr(i), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7));
    }
    for (uint32_t i = 0; i < max_rounds * fanin * workers; ++i) {
        word(get_write_ptr(0))[i] = 0;
    }
    const uint32_t fence = get_semaphore(0);
    noc_semaphore_inc(dest(0, fence), 1);
    if (!port) {
        wait(fence, ports + workers);
        for (uint32_t p = 1; p < ports; ++p) {
            noc_semaphore_inc(dest(p, fence), 1);
        }
        for (uint32_t w = 0; w < workers; ++w) {
            noc_semaphore_inc(dest(ports + w, get_semaphore(1)), 1);
        }
    } else {
        wait(fence);
    }
    *word(get_semaphore(1)) = 1;
    hdr(0)->to_noc_unicast_atomic_inc({remote(port ^ 2, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(addr(0), sizeof(PACKET_HEADER_TYPE));
    wait(credit);
    noc_semaphore_inc(dest(port, credit), 0xffffffffu);
    PacketSender<2, 1, bytes> out;
    uint32_t seq = 0;
    for (uint32_t i = 0, round = 0; i < plan.length; i += workers, ++round) {
        for (uint32_t c = 0; c < fanin; ++c) {
            if (!plan.send(c)) {
                continue;
            }
            const uint32_t idx = fanin * round + c;
            for (uint32_t w = port % 2; w < plan.active(i); w += 2) {
                hdr(seq)->to_noc_fused_unicast_write_atomic_inc(
                    {remote(ports + w, payload(idx)), remote(ports + w, received(idx)), 1u, true}, bytes);
                out.send(sender, addr(seq++));
            }
        }
    }
    out.flush();
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
