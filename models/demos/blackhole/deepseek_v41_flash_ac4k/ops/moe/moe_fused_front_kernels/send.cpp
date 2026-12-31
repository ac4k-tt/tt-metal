// SPDX-License-Identifier: Apache-2.0
// Adapted from fused_router_dispatch/kernels/dispatch_writer.cpp.
// Each router supplies 12 ordered records in D0 CB15 and duplicates the odd rows on D1.
// Each worker distributes its half of X. D0 publishes the 48-row owner fields.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"

namespace {
using tt::tt_fabric::RoutingPlaneConnectionManager;
namespace mesh_api = tt::tt_fabric::mesh::experimental;
constexpr uint32_t groups = 4, lanes = 8, rows = 12, experts = 384;
constexpr uint32_t hidden_bytes = 5120 * 2, record_bytes = 32, field_bytes = 16;
constexpr uint32_t plane_bytes = rows * field_bytes;
constexpr uint8_t edm_noc = tt::tt_fabric::edm_to_local_chip_noc;
static_assert(L1_ALIGNMENT == field_bytes);

struct Peer {
    uint8_t chip;
    uint16_t mesh;
    uint32_t connection, counter, x, y, drain_x, drain_y;
};

// Counters are private to (sender group, writer index). Odd ticks grant
// permission to overwrite, even ticks acknowledge all writes in that direction.
// A peer may already have issued its next odd tick when we check the even tick.
void rendezvous(
    RoutingPlaneConnectionManager& manager,
    volatile PACKET_HEADER_TYPE* header,
    const Peer (&peers)[groups],
    uint32_t group,
    uint32_t expected,
    bool flush) {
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
}  // namespace

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif

    constexpr auto worker = get_compile_time_arg_val(0);
    constexpr auto connections = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto map_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sparse_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<sparse_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), hidden_bytes);
    const auto destinations = TensorAccessor(map_args, get_common_arg_val<uint32_t>(1), experts * 2);
    const uint32_t rank = get_arg_val<uint32_t>(0), group = rank / lanes;
    auto* epoch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    const uint32_t generation = *epoch + 1u;
    Peer peers[groups];
    for (uint32_t q = 0; q < groups; ++q) {
        const uint32_t i = 6 + q * 7;
        peers[q] = {
            static_cast<uint8_t>(get_arg_val<uint32_t>(i)),
            static_cast<uint16_t>(get_arg_val<uint32_t>(i + 1)),
            get_arg_val<uint32_t>(i + 2), get_arg_val<uint32_t>(2 + q),
            get_arg_val<uint32_t>(i + 3), get_arg_val<uint32_t>(i + 4),
            get_arg_val<uint32_t>(i + 5), get_arg_val<uint32_t>(i + 6)};
    }
    size_t arg_index = 6 + groups * 7;
    auto manager = RoutingPlaneConnectionManager::build_from_args<
        RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_index, connections);
    PacketHeaderPool::reset();
    auto* header = PacketHeaderPool::allocate_header();
#ifdef PAIRED_DISPATCH
    constexpr uint32_t capacity = 2;
    const uint32_t windows = (&moe_verify::window())[1].any_source ? 2 : 1;
#else
    constexpr uint32_t capacity = 1, windows = 1;
#endif
    constexpr uint32_t half_bytes = (rows / 2) * hidden_bytes;
    const uint32_t hidden_base = get_write_ptr(16);
    const uint32_t mapping = hidden_base + capacity * half_bytes;
    const uint32_t metadata_base = mapping + experts * 2;
    const uint32_t route_base = get_write_ptr(15);
    for (uint32_t w = 0; w < windows; ++w) {
#ifdef MOE_WINDOW_ARG
        const auto& window = (&moe_verify::window())[w];
        const uint32_t live = window.count;
#else
        constexpr uint32_t live = rows;
#endif
        for (uint32_t t = worker; t < live; t += 2) {
#ifdef MOE_WINDOW_ARG
            const uint32_t page = window.row[t];
#else
            const uint32_t page = t;
#endif
            noc_async_read(x.get_noc_addr(page), hidden_base + w * half_bytes + (t / 2) * hidden_bytes, hidden_bytes);
        }
    }
    noc_async_read(destinations.get_noc_addr(rank), mapping, experts * 2);
    noc_async_read_barrier();
    manager.open_finish();
    rendezvous(manager, header, peers, group, generation * 2u - 1u, false);

    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    auto* map = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(mapping);
    // The two independent routers share the same EP links and one epoch. The
    // output pages remain disjoint except for the internal 12-row audit view.
    for (uint32_t w = 0; w < windows; ++w) {
#ifdef MOE_WINDOW_ARG
        const auto& window = (&moe_verify::window())[w];
        const uint32_t live = window.count;
#else
        constexpr uint32_t live = rows;
#endif
        const uint32_t hidden = hidden_base + w * half_bytes;
        const uint32_t routes = route_base + w * rows * record_bytes;
        const auto sparse = TensorAccessor(sparse_args, get_common_arg_val<uint32_t>(w == 0 ? 2 : 8), hidden_bytes);
        for (uint32_t t = worker; t < live; t += 2) {
            // Q signals only after its NoC writes complete. Consume the current
            // row as soon as its bit arrives, without waiting for unrelated rows.
            do { invalidate_l1_cache(); } while (!(*ready & (1u << (w * rows + t))));
            auto* route = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(routes + t * record_bytes);
            uint32_t mask = 0;
            for (uint32_t s = 0; s < 6; ++s) {
                const uint16_t expert = route[s];
                ASSERT(expert < experts);
                const uint32_t dest = map[expert];
                ASSERT(dest < groups * lanes && dest % lanes == rank % lanes);
                mask |= 1u << (dest / lanes);
            }
            const uint32_t global_row = group * rows + t;
            const uint32_t input = hidden + (t / 2) * hidden_bytes;
            const uint64_t target = sparse.get_noc_addr(global_row, 0, edm_noc);
            for (uint32_t q = 0; q < groups; ++q) {
                if (!(mask & (1u << q))) continue;
                if (q == group) {
                    noc_async_write(input, sparse.get_noc_addr(global_row), hidden_bytes);
                } else {
                    const auto& p = peers[q];
                    mesh_api::fabric_unicast_noc_unicast_write(
                        &manager.get(p.connection).sender, header, p.chip, p.mesh, input, hidden_bytes,
                        tt::tt_fabric::NocUnicastCommandHeader{target});
                    noc_async_writes_flushed();
                }
            }
        }

        if constexpr (worker == 0) {
            // The other window may publish first. Only test the current window's bits.
            const uint32_t mask = ((1u << live) - 1) << (w * rows);
            do { invalidate_l1_cache(); } while ((*ready & mask) != mask);
            const uint32_t metadata = metadata_base + w * 2 * plane_bytes;
            const uint32_t record_arg = w == 0 ? 5 : 9;
#ifdef MOE_WINDOW_ARG
            // Always replace the entire metadata plane, including a source with no live rows.
            // Invalid IDs are outside all four owner ranges. No sparse payload is sent.
            for (uint32_t t = live; t < rows; ++t) {
                auto* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(routes + t * record_bytes);
                for (uint32_t i = 0; i < 4; ++i) {
                    rec[i] = 0xffffffffu;
                    rec[4 + i] = 0;
                }
            }
#endif
            const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(3), 12);
            const auto scores = TensorAccessor(scores_args, get_common_arg_val<uint32_t>(4), 12);
            // The local record tensor feeds the joined tail. The separate 12-row
            // fields preserve the existing candidate route audit without a copy op.
            noc_async_write(routes, get_noc_addr(peers[group].x, peers[group].y, get_common_arg_val<uint32_t>(record_arg)),
                            rows * record_bytes);
#ifdef MOE_WINDOW_ARG
            const uint32_t audit_rows = live;
#elif defined(ROUTE_WINDOW)
            const uint32_t audit_start = get_common_arg_val<uint32_t>(8);
            const uint32_t audit_rows = get_common_arg_val<uint32_t>(9);
#else
            constexpr uint32_t audit_start = 0, audit_rows = rows;
#endif
            for (uint32_t t = 0; t < rows; ++t) {
                const uint32_t rec = routes + t * record_bytes;
                if (t < audit_rows) {
#ifdef MOE_WINDOW_ARG
#ifdef ROUTE_WINDOW
                    const uint32_t page = window.row[t];
#else
                    const uint32_t page = t;
#endif
#else
                    const uint32_t page = audit_start + t;
#endif
                    noc_async_write(rec, ids.get_noc_addr(page), 12);
                    noc_async_write(rec + field_bytes, scores.get_noc_addr(page), 12);
                }
                // Preserve both 16-byte padded fields. H8 uses exactly this stride.
                auto* from = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rec);
                auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(metadata + t * field_bytes);
                for (uint32_t i = 0; i < 4; ++i) {
                    to[i] = from[i];
                    to[plane_bytes / 4 + i] = from[4 + i];
                }
            }
            const uint32_t global_ids = get_common_arg_val<uint32_t>(record_arg + 1) + group * plane_bytes;
            const uint32_t global_scores = get_common_arg_val<uint32_t>(record_arg + 2) + group * plane_bytes;
            for (uint32_t q = 0; q < groups; ++q) {
                const auto& p = peers[q];
                if (q == group) {
                    noc_async_write(metadata, get_noc_addr(p.drain_x, p.drain_y, global_ids), plane_bytes);
                    noc_async_write(metadata + plane_bytes, get_noc_addr(p.drain_x, p.drain_y, global_scores), plane_bytes);
                } else {
                    const uint64_t pages[] = {get_noc_addr(p.drain_x, p.drain_y, global_ids, edm_noc),
                                              get_noc_addr(p.drain_x, p.drain_y, global_scores, edm_noc)};
                    const uint16_t sizes[] = {plane_bytes, plane_bytes};
                    mesh_api::fabric_unicast_noc_scatter_write(
                        &manager.get(p.connection).sender, header, p.chip, p.mesh, metadata, 2 * plane_bytes,
                        tt::tt_fabric::NocUnicastScatterCommandHeader{pages, sizes, 2});
                    noc_async_writes_flushed();
                }
            }
        }
#if defined(PAIRED_DISPATCH) && !defined(ROUTE_WINDOW)
        // Preserve lower-then-upper overwrite order for the window-local audit tensor.
        if constexpr (worker == 0) {
            if (w + 1 < windows) noc_async_write_barrier();
        }
#endif
    }
    noc_async_write_barrier();
    rendezvous(manager, header, peers, group, generation * 2u, true);
    *epoch = generation;
    manager.close();
    noc_async_full_barrier();
}
