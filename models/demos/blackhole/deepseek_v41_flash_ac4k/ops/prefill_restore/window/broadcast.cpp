// SPDX-License-Identifier: Apache-2.0
#include "rows.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace handoff;
void kernel_main() {
    namespace fab = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fab::RoutingPlaneConnectionManager;
    const uint32_t port = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2);
    const uint32_t end = get_arg_val<uint32_t>(4), start = get_arg_val<uint32_t>(5);
    const uint32_t begin = (end - window) / rows * rows;
    const uint32_t packets = (end - begin + rows - 1) / rows;
    size_t cursor = 7;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    const uint32_t base = get_write_ptr(0);
    auto header_addr = [&](uint32_t i) { return base + 12288 + 128 * (i % 2); };
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(header_addr(i)); };
    for (uint32_t i = 0; i < 2; ++i) {
        fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(6));
    }
    for (uint32_t i = 0; i < layers * max_packets; ++i) {
        *word(base + i * 16) = 0;
    }
    const uint32_t fence = get_semaphore(0);
    noc_semaphore_inc(addr(0, fence), 1);
    if (!port) {
        wait(fence, ports + layers);
        for (uint32_t p = 1; p < ports; ++p) {
            noc_semaphore_inc(addr(p, fence), 1);
        }
        for (uint32_t i = 0; i < layers; ++i) {
            noc_semaphore_inc(addr(ports + i, get_semaphore(1)), 1);
        }
    } else {
        wait(fence);
    }
    header(0)->to_noc_unicast_atomic_inc({remote(port ^ 2, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(header_addr(0), sizeof(PACKET_HEADER_TYPE));
    wait(credit);
    noc_semaphore_inc(addr(port, credit), 0xffffffffu);
    uint32_t seq = 0;
    // All links follow the same (packet, layer) order. Each layer's
    // spanning tree has a single parent per non-owner chip.
    for (uint32_t j = 0; j < packets; ++j) {
        const uint32_t root = (begin + j * rows - start) / stripe;
        for (uint32_t layer = port % 2; layer < layers; layer += 2) {
            if (!(children(rank, root, layer) & (1u << (port / 2)))) {
                continue;
            }
            wait(ready(layer, j));
            if (seq >= 2) {
                noc_async_writes_flushed();
            }
            const uint32_t buf = page(seq % 2), w = ports + layer;
            noc_async_read<bytes>(addr(w, page(j)), buf, bytes);
            header(seq)->to_noc_fused_unicast_write_atomic_inc(
                {remote(w, page(j)), remote(w, arrived(j)), 1u, true}, bytes);
            noc_async_read_barrier();
            sender.wait_for_empty_write_slot();
            sender.send_current_slot_non_blocking(buf, bytes, header_addr(seq));
            ++seq;
        }
    }
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
