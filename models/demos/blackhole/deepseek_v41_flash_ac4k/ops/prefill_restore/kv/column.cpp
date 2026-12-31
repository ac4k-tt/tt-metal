// SPDX-License-Identifier: Apache-2.0
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_send.hpp"
#include "pages.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace restore;

void kernel_main() {
    namespace fab = tt::tt_fabric;
    using Manager = fab::RoutingPlaneConnectionManager;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    const uint32_t rank = get_arg_val<uint32_t>(0), port = get_arg_val<uint32_t>(1);
    const Path route(rank, get_arg_val<uint32_t>(2) / get_compile_time_arg_val(0));
    const uint32_t n = get_arg_val<uint32_t>(4), count = steps(n);
    const uint32_t credit = get_arg_val<uint32_t>(5);
    size_t cursor = 8;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    const auto addr = [&](uint32_t k) { return get_write_ptr(0) + 3072 + k % 4 * 128; };
    const auto header = [&](uint32_t k) { return reinterpret_cast<Header>(addr(k)); };
    for (uint32_t k = 0; k < 4; ++k) {
        fab::fabric_set_unicast_route(header(k), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7));
    }
    for (uint32_t w = 0; w < workers; ++w) {
        *word(ready(w)) = 0;
    }
    for (uint32_t i = 0; i < depth; ++i) {
        *word(read_done(i)) = 0;
    }
    const uint32_t fence = get_semaphore(0);
    noc_semaphore_inc(dest(0, fence), 1);
    if (!port) {
        wait(fence, senders + workers);
        for (uint32_t p = 1; p < senders; ++p) {
            noc_semaphore_inc(dest(p, fence), 1);
        }
        for (uint32_t w = 0; w < workers; ++w) {
            noc_semaphore_inc(dest(senders + w, get_semaphore(1)), 1);
        }
    } else {
        wait(fence);
    }
    *word(get_semaphore(1)) = 1;
    auto signal = [&](uint32_t p) {
        header(0)->to_noc_unicast_atomic_inc({remote(port ^ 2, p), 1u});
        sender.wait_for_empty_write_slot();
        sender.send_payload_flush_blocking_from_address(addr(0), sizeof(PACKET_HEADER_TYPE));
    };
    signal(credit);
    wait(credit);
    noc_semaphore_inc(dest(port, credit), 0xffffffffu);
    if (port / 2 == route.direction && route.hop < 3) {
        PacketSender<2, 1, bytes> out;
        uint32_t seq = 0;
        for (uint32_t t = 0; t < count; ++t) {
            if (t >= depth) {
                wait(get_semaphore(2), t + 1 - depth);
            }
            for (uint32_t w = port % 2; w < active(n, t); w += 2) {
                const auto destination = remote(senders + w, payload(t));
                const auto flag = remote(senders + w, received(t));
                header(seq)->to_noc_fused_unicast_write_atomic_inc({destination, flag, 1u, true}, bytes);
                out.send(sender, addr(seq++));
            }
        }
        out.flush();
    } else if (port / 2 != route.direction && route.hop) {
        const uint32_t readers = workers / 2 + (route.hop < 3);
        for (uint32_t t = 0; t + depth < count; ++t) {
            wait(read_done(t), (t / depth + 1) * readers);
            signal(get_semaphore(2));
        }
    }
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
