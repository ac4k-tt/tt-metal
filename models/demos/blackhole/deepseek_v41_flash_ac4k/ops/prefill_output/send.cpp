// SPDX-License-Identifier: Apache-2.0
#include "plan.hpp"
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_send.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace output_pipe;

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), port = get_arg_val<uint32_t>(1), d = port / 2;
    namespace fab = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fab::RoutingPlaneConnectionManager;
    const uint32_t credit = get_arg_val<uint32_t>(2);
    size_t cursor = 5;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    auto at = [&](uint32_t i) { return status() + 18432 + 128 * (i % send_batch); };
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(at(i)); };
    for (uint32_t i = 0; i < send_batch; ++i) {
        fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4));
    }
    for (uint32_t i = 0; i < 550; ++i) {
        *word(status() + 32 * i) = 0;
    }
    const auto fence = get_semaphore(0);
    noc_semaphore_inc(local(0, fence), 1);
    if (port == 0) {
        wait(fence, ports + cores);
        for (uint32_t i = 1; i < ports; ++i) {
            noc_semaphore_inc(local(i, fence), 1);
        }
    } else {
        wait(fence);
    }
    *word(get_semaphore(1)) = 1;
    header(0)->to_noc_unicast_atomic_inc({remote(port, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(at(0), sizeof(PACKET_HEADER_TYPE));
    wait(credit);
    noc_semaphore_inc(local(port, credit), 0xffffffffu);
    PacketSender<packet_in, 1, chunk> in;
    uint32_t seq = 0;
    auto deliver = [&](uint64_t dst, uint64_t event) {
        header(seq)->to_noc_fused_unicast_write_atomic_inc({dst, event, 1u, true}, chunk);
        in.send(sender, at(seq++));
    };
    for (uint32_t s = 0; s < 3; ++s) {
        uint32_t col = x_origin(rank, d, s);
        for (uint32_t p = s < 2 ? port % 2 : port; p < xp; p += s < 2 ? 2 : ports) {
            const auto dst = id(p % rows, col), j = p / rows;
            deliver(remote(dst, get_write_ptr(source_x) + j * chunk), remote(dst, x_done(j)));
        }
    }
    const auto next = 2 * ((d + 1) % 3);
    auto relay_stage = [](uint32_t s) { return s == 1 ? 3u : s == 2 ? 4u : 5u; };
    for (uint32_t s = 0; s < 6; ++s) {
        const uint32_t slot = tiled_tp8::target(d, s);
        const uint32_t lane = slot < 16 ? slot - 8 : slot - 16;
        const auto base = slot < 16 ? get_write_ptr(raw_w) : get_write_ptr(relay_w);
        for (uint32_t p = tiled_tp8::first(port, s); p < wp; p += tiled_tp8::stride(s)) {
            const auto dst = id(lane, p % cols), j = p / cols;
            const auto event = slot < 16 ? remote(dst, w_done(j)) : remote(next + p % 2, w_start(relay_stage(s), p));
            deliver(remote(dst, base + j * chunk), event);
        }
    }
    in.flush();
    seq = 0;
    PacketSender<packet_out, 1, packet> result;
    for (uint32_t s = 0; s < 6; ++s) {
        const uint32_t slot = tiled_tp8::target(d, s);
        const uint32_t lane = slot < 16 ? slot - 8 : slot - 16;
        const auto base = slot < 16 ? get_write_ptr(raw_y) : get_write_ptr(relay_y);
        for (uint32_t p = tiled_tp8::first(port, s); p < yp; p += tiled_tp8::stride(s)) {
            const auto target = id(lane, p % cols), j = p / cols;
            const auto dst = remote(target, base + j * packet);
            const auto event = slot < 16 ? remote(target, y_done(j)) : remote(next + p % 2, y_start(relay_stage(s), p));
            header(seq)->to_noc_fused_unicast_write_atomic_inc({dst, event, 1u, true}, packet);
            result.send(sender, at(seq++));
        }
    }
    result.flush();
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
