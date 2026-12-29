// SPDX-License-Identifier: Apache-2.0
// A logical TP or DP neighbor need not be a physical neighbor on the folded mesh.
// Use the same addressed route for writes and completion notifications.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"

namespace {
namespace fabric = tt::tt_fabric;
namespace mesh_api = fabric::mesh::experimental;
using Manager = fabric::RoutingPlaneConnectionManager;
constexpr uint8_t edm_noc = fabric::edm_to_local_chip_noc;
constexpr uint32_t ranks = get_compile_time_arg_val(0);
struct Peer {
    uint8_t chip;
    uint16_t mesh;
    uint32_t connection;
    uint32_t x;
    uint32_t y;
};

// Each link owns a separate worker. Enter and leave use different words: a fast
// peer may enter the next operation while we are still draining the last one.
// Before it can notify completion again, it needs our next enter notification.
void rendezvous(Manager& manager, volatile PACKET_HEADER_TYPE* header, const Peer (&peers)[ranks],
                uint32_t rank, uint32_t address, bool flush) {
    for (uint32_t q = 0; q < ranks; ++q) {
        if (q == rank) continue;
        const auto& p = peers[q];
        mesh_api::fabric_unicast_noc_unicast_atomic_inc(
            &manager.get(p.connection).sender, header, p.chip, p.mesh,
            fabric::NocUnicastAtomicIncCommandHeader{get_noc_addr(p.x, p.y, address, edm_noc), 1, flush});
        noc_async_writes_flushed();
    }
    auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    noc_semaphore_wait(word, ranks - 1);
    noc_semaphore_set(word, 0);
}
}  // namespace

void kernel_main() {
    constexpr auto connections = get_compile_time_arg_val(1);
    constexpr auto workers = get_compile_time_arg_val(2);
    constexpr auto pages = get_compile_time_arg_val(3);
    constexpr auto inner = get_compile_time_arg_val(4);
    constexpr auto page_bytes = get_compile_time_arg_val(5);
    constexpr auto packet = get_compile_time_arg_val(6);
    constexpr bool widen = get_compile_time_arg_val(7);
    constexpr auto input_args = TensorAccessorArgs<8>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0), page_bytes);
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1), widen ? ranks * page_bytes : page_bytes);
    const uint32_t rank = get_arg_val<uint32_t>(2);
    const uint32_t worker = get_arg_val<uint32_t>(3);
    const uint32_t enter = get_arg_val<uint32_t>(4);
    const uint32_t done = get_arg_val<uint32_t>(5);
    size_t pos = 6;
    Peer peers[ranks];
    for (auto& p : peers) {
        p.chip = get_arg_val<uint32_t>(pos++);
        p.mesh = get_arg_val<uint32_t>(pos++);
        p.connection = get_arg_val<uint32_t>(pos++);
        p.x = get_arg_val<uint32_t>(pos++);
        p.y = get_arg_val<uint32_t>(pos++);
    }
    auto manager = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(pos, connections);
    PacketHeaderPool::reset();
    auto* header = PacketHeaderPool::allocate_header();
    rendezvous(manager, header, peers, rank, enter, false);
    const uint32_t scratch = get_write_ptr(0);
    constexpr uint32_t chunks = (page_bytes + packet - 1) / packet;
    for (uint32_t i = worker; i < pages * chunks; i += workers) {
        const uint32_t page = i / chunks;
        const uint32_t offset = (i % chunks) * packet;
        const uint32_t bytes = page_bytes - offset < packet ? page_bytes - offset : packet;
        const uint32_t dest_page = widen ? page : (page / inner * ranks + rank) * inner + page % inner;
        const uint32_t dest_offset = offset + (widen ? rank * page_bytes : 0);
        noc_async_read(input.get_noc_addr(page, offset), scratch, bytes);
        noc_async_read_barrier();
        noc_async_write(scratch, output.get_noc_addr(dest_page, dest_offset), bytes);
        const auto remote = output.get_noc_addr(dest_page, dest_offset, edm_noc);
        for (uint32_t step = 1; step < ranks; ++step) {
            const auto& p = peers[(rank + step) % ranks];
            mesh_api::fabric_unicast_noc_unicast_write(
                &manager.get(p.connection).sender, header, p.chip, p.mesh, scratch, bytes,
                fabric::NocUnicastCommandHeader{remote});
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    }
    rendezvous(manager, header, peers, rank, done, true);
    manager.close();
    noc_async_full_barrier();
}
