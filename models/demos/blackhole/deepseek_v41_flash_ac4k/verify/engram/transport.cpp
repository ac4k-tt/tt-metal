// SPDX-License-Identifier: Apache-2.0
// Adapted from the tt-metal experimental TP8 collective transport kernel.
// A single immutable gate inbox doubles as the source of every Fabric relay.
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "residual_io.h"
#include "port_ring.h"
#include "gate_packet.h"
#include "tp_columns.h"
#include "key_slots.h"
#include "live_packet.h"
#include "receiver_args.h"
#include "worker_id.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {
using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
using Words = volatile tt_l1_ptr uint32_t*;
inline Words words(uint32_t addr) { return reinterpret_cast<Words>(addr); }
inline void wait(uint32_t addr, uint32_t value = 1) { noc_semaphore_wait_min(words(addr), value); }
constexpr uint32_t ports = 6, gates = 40, pages = 25, streams = 5;
constexpr uint32_t workers = 2 * gates;
inline uint32_t owner(uint32_t j) { return j >= 2 ? gates : 0; }
inline uint32_t slot_index(uint32_t j) { return j >= 2 ? j - 2 : j; }
inline uint32_t payload_slot(uint32_t block) { return slot_index(block / gates); }
#ifdef ENGRAM_HALF_TILE
constexpr uint32_t tile_bytes = 1024;
#else
constexpr uint32_t tile_bytes = 2048;
#endif
constexpr uint32_t inbox_stride = engram::inbox_tiles * tile_bytes;
constexpr uint32_t bytes = 3 * tile_bytes;
constexpr uint32_t network_xy[ports + workers] = {ENGRAM_NET_XY};
constexpr uint32_t extra_args = 7;
constexpr uint32_t first_cmd = extra_args + 1;
}  // namespace

void kernel_main() {
    namespace fab = tt::tt_fabric;
    const uint32_t x_coord = get_absolute_logical_x();
    const bool receiving = (x_coord >= 2 && x_coord <= 5) || x_coord >= 8;
    const engram::Receiver receiver{
        receiving ? get_common_arg_val<uint32_t>(2 + engram::column(x_coord, get_absolute_logical_y()))
                  : get_arg_val<uint32_t>(1)};
    const uint32_t credit = receiving ? 0 : get_arg_val<uint32_t>(3);
    const uint32_t rank = get_common_arg_val<uint32_t>(0), id = receiver.id();
    const uint32_t count = id < ports ? get_arg_val<uint32_t>(6) : receiver.remote_count();
    const bool sending = id < ports;
    const uint32_t control = get_write_ptr(7), fence = get_semaphore(0);
    const uint32_t inbox = get_write_ptr(0);
    const uint32_t lengths = control + 8000;
    if (sending) {
        const InterleavedPow2AddrGen<true> ctrl = {get_arg_val<uint32_t>(extra_args), 7};
        noc_async_read<32>(ctrl.get_noc_addr(1), lengths, 32);
    }
    auto command = [&](uint32_t i) { return get_arg_val<uint32_t>(first_cmd + i); };
    // Fabric headers use NoC 0 coordinates. Local BRISC atomics must use
    // its own NIU so the reader can drain its independent atomic counter.
    auto address = [&](uint32_t core, uint32_t local, uint8_t noc = noc_index) {
        const uint32_t xy = network_xy[core];
        return safe_get_noc_addr(xy & 255, xy >> 8, local, noc);
    };
    auto ready = [&](uint32_t j) { return control + 32000 + 32 * j; };
    auto arrival = [&](uint32_t j) {
        // The Fabric write itself releases the consumer even if the relay
        // worker is polling another stream's arrival.
        return ready(j);
    };
    auto publish = [&](uint32_t j) { *words(ready(j)) = 1; };

    // CB6 is a local, one-way transfer from the gate reader. The latter
    // publishes before waiting on CB8 or on any remote data. A port has
    // no CB6 and uses its independent control read instead.
    bool local_idle = false;
    if (!sending) {
        cb_wait_front(6, 1);
        const auto header_layout = LivePacket<tile_bytes / 512>::from_header(words(get_read_ptr(6)));
        local_idle = header_layout.empty();
    }
    WAYPOINT("TP00");
    if (sending) {
        *words(control) = 0;
    } else {
        for (uint32_t j = 0; j < streams; ++j) {
            *words(ready(j)) = 0;
        }
        // The reader must never observe flags left over from a prior replay.
        cb_reserve_back(8, 1);
        cb_push_back(8, 1);
    }

    // A remote sender waits for inbox reset. In streaming mode the credit
    // exchange is independent of projection completion. Credits outlive the
    // program so a faster peer may start the next trace safely.
    noc_semaphore_inc(address(0, fence), 1);
    WAYPOINT("TP00");
    if (sending) {
        using Manager = fab::RoutingPlaneConnectionManager;
        size_t cursor = first_cmd + count;
        // All TP peers consult the same control row. Four positions
        // per slot fit in two tiles, including slots that are empty.
        noc_async_read_barrier();
        const auto layout = LivePacket<tile_bytes / 512>::from_header(words(lengths));
        const bool small = layout.compact();
        const uint32_t payload = small ? 4 * layout.column_bytes() : bytes;
        const uint32_t origin_slot = small ? control + 40960 : inbox;
        const uint32_t stride = small ? payload : inbox_stride;
        WAYPOINT("OPEN");
        auto conn = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
        auto& sender = conn.get(0).sender;
        constexpr bool full = false;
        using Ring = engram::PortRing<bytes, full, false>;
        constexpr uint32_t slots = Ring::slots;
#ifndef ENGRAM_LOOKAHEAD
#define ENGRAM_LOOKAHEAD 3
#endif
        static_assert(ENGRAM_LOOKAHEAD >= 2 && ENGRAM_LOOKAHEAD < Ring::tags);
        const uint32_t headers = control + Ring::headers, staging = control + Ring::start;
        auto header = [&](uint32_t i) { return reinterpret_cast<Header>(headers + 128 * (i % slots)); };
        for (uint32_t i = 0; i < slots; ++i) {
            fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
        }
        if (id == 0) {
            WAYPOINT("SYNC");
            wait(fence, ports + workers);
            for (uint32_t i = 1; i < ports; ++i) {
                noc_semaphore_inc(address(i, fence), 1);
            }
            // Only the 25 gate cores with a local source need to know that
            // every port has reset its flags before they issue notifications.
            for (uint32_t p = 0; p < pages; ++p) {
                const uint32_t block = engram::logical_block(rank, p);
                noc_semaphore_inc(address(ports + block % gates + owner(block / gates), fence), 1);
            }
        } else {
            WAYPOINT("FENC");
            wait(fence);
        }
        header(0)->to_noc_unicast_atomic_inc({address(id, credit, 0), 1u});
        sender.wait_for_empty_write_slot();
        sender.send_payload_flush_blocking_from_address(headers, sizeof(PACKET_HEADER_TYPE));
        WAYPOINT("CRED");
        wait(credit);
        noc_semaphore_inc(address(id, credit), 0xffffffffu);

        // Even a completely inactive TP8 participates in every fence,
        // connection and credit exchange, including native plane handoffs.
        // Only data transfers and their matching waits are suppressed.
        if (!layout.empty()) {
            // Sender state is private to this port. In the steady-state loop
            // the only other NoC operations are reads and local flush checks.
            constexpr uint32_t prefix = 0, pitch = bytes;
            uint32_t next = 0;
            Ring ring;
            // One bit per command. A page has exactly one publisher, so the
            // addition of powers of two never carries into a neighboring bit.
            uint32_t pending = (1u << count) - 1;
            uint32_t selected[slots];
            for (uint32_t i = 0; i < count; ++i) {
                while (next < count && next < i + ENGRAM_LOOKAHEAD) {
                    invalidate_l1_cache();
                    uint32_t available = *words(control) & pending;
                    if (next != i && available == 0)
                        break;
                    while (!available) {
                        invalidate_l1_cache();
                        available = *words(control) & pending;
                    }
                    const uint32_t pos = __builtin_ctz(available);
                    pending &= ~(1u << pos);
                    const uint32_t block = command(pos) & 255;
                    selected[next % slots] = block;
                    if (next == ring.limit) {
                        noc_async_writes_flushed();
                        ring.flushed(i);
                    }
                    const uint32_t j = block / gates, worker = ports + block % gates + owner(j);
                    const uint32_t slot = next % slots;
                    {
                        noc_async_read_set_trid(Ring::trid(next));
                        noc_async_read<bytes>(
                            address(worker, origin_slot + payload_slot(block) * stride),
                            staging + slot * pitch + prefix,
                            payload);
                    }
                    ++next;
                }
                noc_async_read_set_trid(0);
                const uint32_t block = selected[i % slots], j = block / gates;
                [[maybe_unused]] const uint32_t worker = ports + block % gates + owner(j), slot = i % slots;
                const uint32_t head = headers + 128 * slot;
                const auto dst = address(worker, origin_slot + payload_slot(block) * stride, 0);
                reinterpret_cast<Header>(head)->to_noc_fused_unicast_write_atomic_inc(
                    {dst, address(worker, arrival(j), 0), 1u, true}, payload);
                [[maybe_unused]] const uint32_t source = staging + slot * bytes;
                noc_async_read_barrier_with_trid(Ring::trid(i));
                sender.wait_for_empty_write_slot();
                sender.send_current_slot_non_blocking(source, payload, head);
            }
        }
        noc_async_writes_flushed();
        WAYPOINT("DONE");
        conn.close();
    } else {
        // The receiver has no unique arguments. Expand the small
        // notification table before polling, while projection runs.
        auto read_shifts = [&](uint32_t block) {
            const uint32_t word = get_common_arg_val<uint32_t>(2 + workers + block / 2);
            return engram::Receiver::expand(word, block);
        };
        const uint32_t lane_base = id - ports + gates * receiver.pair();
        const uint32_t masks[3] = {
            read_shifts(lane_base),
            read_shifts(lane_base + gates),
            receiver.pair() ? read_shifts(lane_base + 2 * gates) : 0};
        auto shift_for = [&](uint32_t j) { return masks[slot_index(j)]; };
        auto notify = [&](uint32_t port, uint32_t block) {
            const uint32_t shifts = shift_for(block / gates);
            const uint32_t bit = (shifts >> (5 * port)) & 31;
            noc_semaphore_inc(address(port, control), 1u << bit);
        };
        const uint32_t gate = (id - ports) % gates;
        const uint32_t p = (gate + gates - (rank * pages) % gates) % gates;
        const uint32_t block = engram::logical_block(rank, p), local_stream = block / gates;
        bool local_pending = !local_idle && p < pages && id == ports + gate + owner(local_stream);
        auto release_local = [&]() {
            // Each projection core contributes the number of BF16 tiles
            // it actually wrote to this slot. A page may straddle banks.
            WAYPOINT("PROJ");
            wait(get_semaphore(7), 4);
            publish(local_stream);
            wait(fence);
            for (uint32_t port = p % 2; port < ports; port += 2) {
                notify(port, block);
            }
        };
        auto deliver = [&](uint32_t cmd) {
            [[maybe_unused]] const uint32_t block = cmd & 255, j = block / gates;
            // The reader consumes in gate order independently of the relay
            // dependency order. All source slots stay read-only until exit.
            uint32_t mask = cmd >> 8;
            for (uint32_t port = 0; mask; mask >>= 1, ++port) {
                if (mask & 1) {
                    notify(port, block);
                }
            }
        };
        // At most three independent, permanently addressed slots. Receipt
        // of one key must not delay a relay for another stream.
        uint32_t pending = local_idle ? 0 : (1u << count) - 1;
        // Decode once, not on every pass over a pending mailbox.
        uint32_t decoded[3];
        for (uint32_t i = 0; i < count; ++i) decoded[i] = receiver.command(i);
        while (pending || local_pending) {
            invalidate_l1_cache();
            if (local_pending && *words(get_semaphore(7)) >= 4) {
                release_local();
                local_pending = false;
            }
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t cmd = decoded[i];
                if ((pending & (1u << i)) && *words(arrival((cmd & 255) / gates))) {
                    deliver(cmd);
                    pending &= ~(1u << i);
                }
            }
        }
        // Relay notifications have all been issued. Both DMs now consume
        // CB5 without changing its read pointer until every write completes.
        const uint32_t lane = (id - ports) % gates;
        const uint32_t first = 2 * ((id - ports) / gates);
        const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
        const InterleavedPow2AddrGen<true> y = {y_addr, 12};
        for (uint32_t item = first; item < first + 2; ++item) {
            cb_wait_front(5, 4 * (item - first + 1));
            const uint32_t h = item;
            for (uint32_t j = 1; j < 4; j += 2) {
                const uint32_t k = engram::store_tile(lane, h, j), col = h * 160 + lane * 4 + k;
                const uint32_t src = get_read_ptr(5) + ((item - first) * 4 + k) * 4096;
                engram::write_residual<tile_bytes * 2>(src, y, col);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_set(words(get_semaphore(6)), 1);
    }
    WAYPOINT("DRAN");
    noc_async_atomic_barrier();
}
