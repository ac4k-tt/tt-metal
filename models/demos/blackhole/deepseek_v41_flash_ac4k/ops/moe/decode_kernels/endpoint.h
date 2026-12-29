// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"

namespace decode {
using tt::tt_fabric::RoutingPlaneConnectionManager;
namespace mesh_api = tt::tt_fabric::mesh::experimental;
constexpr uint32_t groups = 4, lanes = 8, row_bytes = 10240;
constexpr uint8_t edm_noc = tt::tt_fabric::edm_to_local_chip_noc;
constexpr auto worker = get_compile_time_arg_val(0);
constexpr auto links = get_compile_time_arg_val(1);
constexpr auto connections = get_compile_time_arg_val(2);

struct Peer {
    uint8_t chip;
    uint16_t mesh;
    uint32_t connection, counter, x, y, drain_x, drain_y;
};

struct Endpoint {
    uint32_t rank = get_arg_val<uint32_t>(0);
    uint32_t group = rank / lanes;
    volatile tt_l1_ptr uint32_t* epoch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    Peer peers[groups];
    uint32_t packet = get_arg_val<uint32_t>(6 + groups * 7);
    size_t offset = 7 + groups * 7;
    RoutingPlaneConnectionManager manager = RoutingPlaneConnectionManager::build_from_args<
        RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(offset, connections);
    volatile PACKET_HEADER_TYPE* header;

    Endpoint() {
        PacketHeaderPool::reset();
        header = PacketHeaderPool::allocate_header();
        for (uint32_t q = 0; q < groups; ++q) {
            const uint32_t i = 6 + q * 7;
            peers[q] = {
                static_cast<uint8_t>(get_arg_val<uint32_t>(i)),
                static_cast<uint16_t>(get_arg_val<uint32_t>(i + 1)),
                get_arg_val<uint32_t>(i + 2), get_arg_val<uint32_t>(2 + q),
                get_arg_val<uint32_t>(i + 3), get_arg_val<uint32_t>(i + 4),
                get_arg_val<uint32_t>(i + 5), get_arg_val<uint32_t>(i + 6)};
        }
    }

    // Each peer owns a separate counter. Odd ticks grant reuse of the output
    // pages, even ticks fence the writes. A following odd tick can arrive early.
    void rendezvous(uint32_t expected, bool flush) {
        for (uint32_t q = 0; q < groups; ++q) {
            if (q == group) continue;
            const auto& p = peers[q];
            const auto dest = get_noc_addr(p.x, p.y, peers[group].counter, edm_noc);
            mesh_api::fabric_unicast_noc_unicast_atomic_inc(
                &manager.get(p.connection).sender, header, p.chip, p.mesh,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dest, 1, flush});
            noc_async_writes_flushed();
        }
        for (uint32_t q = 0; q < groups; ++q) {
            if (q == group) continue;
            auto* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(peers[q].counter);
            do { invalidate_l1_cache(); } while (*counter - expected >= 0x80000000u);
        }
    }

    void begin() {
        manager.open_finish();
        rendezvous(*epoch * 2u + 1u, false);
    }

    void finish() {
        noc_async_write_barrier();
        rendezvous(*epoch * 2u + 2u, true);
        *epoch = *epoch + 1u;
        manager.close();
        noc_async_full_barrier();
    }

    template <class Accessor>
    void send(uint32_t q, uint32_t src, const Accessor& buffer, uint32_t row) {
        if (q == group) {
            noc_async_write(src, buffer.get_noc_addr(row), row_bytes);
            noc_async_writes_flushed();
        } else {
            const auto& p = peers[q];
            for (uint32_t start = 0; start < row_bytes; start += packet) {
                const uint32_t size = row_bytes - start < packet ? row_bytes - start : packet;
                mesh_api::fabric_unicast_noc_unicast_write(
                    &manager.get(p.connection).sender, header, p.chip, p.mesh, src + start, size,
                    tt::tt_fabric::NocUnicastCommandHeader{buffer.get_noc_addr(row, start, edm_noc)});
                noc_async_writes_flushed();
            }
        }
    }
};
}  // namespace decode
