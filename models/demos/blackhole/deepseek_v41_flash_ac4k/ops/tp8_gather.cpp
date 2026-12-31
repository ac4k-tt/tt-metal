// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {
using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
using Words = volatile tt_l1_ptr uint32_t*;
inline Words words(uint32_t addr) { return reinterpret_cast<Words>(addr); }
inline void wait(uint32_t addr, uint32_t value = 1) { noc_semaphore_wait_min(words(addr), value); }
constexpr uint32_t ports = 6;
}  // namespace

void kernel_main() {
    namespace fab = tt::tt_fabric;
    constexpr uint32_t tile = get_compile_time_arg_val(0);
    constexpr auto spec = TensorAccessorArgs<1>();
    constexpr auto out_spec = TensorAccessorArgs<spec.next_compile_time_args_offset()>();
    const uint32_t rank = get_arg_val<uint32_t>(0), id = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(spec, get_arg_val<uint32_t>(2), tile);
    const auto y = TensorAccessor(out_spec, get_arg_val<uint32_t>(3), tile);
    const uint32_t run_tiles = get_arg_val<uint32_t>(4), page = get_arg_val<uint32_t>(5);
    const uint32_t workers = get_arg_val<uint32_t>(6), pages = get_arg_val<uint32_t>(7);
    const uint32_t credit = get_arg_val<uint32_t>(8), pitch = get_arg_val<uint32_t>(9);
    const uint32_t extra = get_arg_val<uint32_t>(10), count = get_arg_val<uint32_t>(13);
    const uint32_t start = 14 + ports + workers;
    const uint32_t slots = (pages + workers - 1) / workers;
    const uint32_t control = get_write_ptr(7), fence = get_semaphore(0);
    auto command = [&](uint32_t i) { return get_arg_val<uint32_t>(start + i); };
    auto address = [&](uint32_t core, uint32_t local) {
        const uint32_t xy = get_arg_val<uint32_t>(14 + core);
        return safe_get_noc_addr(xy & 255, xy >> 8, local, 0);
    };
    auto length = [&](uint32_t p) { return p < extra ? page : page - 64; };
    auto offset = [&](uint32_t p) { return p * page - (p > extra ? 64 * (p - extra) : 0); };
    auto buffer = [&](uint32_t slot, uint32_t j) {
        return get_write_ptr(0) + (slot * slots + j) * pitch;
    };
    // Counters are local to this program. Receivers index them by destination
    // slot, senders by the source slot whose write they depend on.
    auto arrival = [&](uint32_t slot, uint32_t j) { return control + 32 * (8 * j + slot); };
    // Sender 2*d + (p % 2) only handles pages of one parity. Dropping that
    // bit keeps all 256 x 8 gather counters below the header area in CB7.
    auto ready = [&](uint32_t p, uint32_t slot) { return control + 32 * (8 * (p / 2) + slot); };
    if (id < ports) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t code = command(i);
            if (code >> 14) {
                *words(ready(code & 255, (code >> 8) & 7)) = 0;
            }
        }
    } else {
        for (uint32_t i = 0; i < 8 * slots; ++i) {
            *words(control + 32 * i) = 0;
        }
        // Pages may span multiple interleaved tiles, or cover only a face.
        for (uint32_t p = id - ports, j = 0; p < pages; p += workers, ++j) {
            uint32_t local = buffer(rank, j);
            for (uint32_t pos = offset(p), left = length(p); left;) {
                const uint32_t skip = pos % tile, n = left < tile - skip ? left : tile - skip;
                noc_async_read(x.get_noc_addr(pos / tile, skip), local, n);
                local += n;
                pos += n;
                left -= n;
            }
        }
        noc_async_read_barrier();
    }
    // Announce that local input and all remote inboxes are safe. Credits
    // reside outside the program's transient L1 allocations across replays.
    noc_semaphore_inc(address(0, fence), 1, 0);
    if (id < ports) {
        using Manager = fab::RoutingPlaneConnectionManager;
        size_t cursor = start + count;
        auto conn = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
        auto& sender = conn.get(0).sender;
        const uint32_t headers = control + 44032, staging = control + 45056;
        auto header = [&](uint32_t i) { return reinterpret_cast<Header>(headers + 128 * (i & 1)); };
        for (uint32_t i = 0; i < 2; ++i) {
            fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(11), get_arg_val<uint32_t>(12));
        }
        if (id == 0) {
            wait(fence, ports + workers);
            for (uint32_t i = 1; i < ports; ++i) {
                noc_semaphore_inc(address(i, fence), 1, 0);
            }
        } else {
            wait(fence);
        }
        header(0)->to_noc_unicast_atomic_inc({address(id, credit), 1u});
        sender.wait_for_empty_write_slot();
        sender.send_payload_flush_blocking_from_address(headers, sizeof(PACKET_HEADER_TYPE));
        wait(credit);
        // Consume exactly one token even if a faster neighbor already posted
        // its next invocation before this sender runs.
        noc_semaphore_inc(address(id, credit), 0xffffffffu, 0);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t code = command(i), p = code & 255;
            const uint32_t src = (code >> 8) & 7, dst = (code >> 11) & 7;
            const uint32_t worker = ports + p % workers, j = p / workers;
            const uint32_t local = staging + (i & 1) * 8192;
            if (code >> 14) {
                wait(ready(p, src));
            }
            if (i >= 2) {
                noc_async_writes_flushed();
            }
            const uint32_t bytes = length(p);
            noc_async_read<8192>(address(worker, buffer(src, j)), local, bytes);
            header(i)->to_noc_fused_unicast_write_atomic_inc(
                {address(worker, buffer(dst, j)), address(worker, arrival(dst, j)), 1u, true}, bytes);
            noc_async_read_barrier();
            sender.wait_for_empty_write_slot();
            sender.send_current_slot_non_blocking(local, bytes, headers + 128 * (i & 1));
        }
        noc_async_writes_flushed();
        conn.close();
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t code = command(i), p = code & 255, slot = (code >> 8) & 7;
            wait(arrival(slot, p / workers));
            for (uint32_t list = code >> 12; list; list >>= 4) {
                noc_semaphore_inc(address((list & 15) - 1, ready(p, slot)), 1, 0);
            }
        }
        // A rank contributes one tile row for dim=3, the full shard for dim=2.
        for (uint32_t p = id - ports, j = 0; p < pages; p += workers, ++j) {
            for (uint32_t s = 0; s < 8u; ++s) {
                uint32_t local = buffer(s, j);
                for (uint32_t pos = offset(p), left = length(p); left;) {
                    const uint32_t t = pos / tile, skip = pos % tile;
                    const uint32_t dest = (t / run_tiles * 8 + s) * run_tiles + t % run_tiles;
                    const uint32_t n = left < tile - skip ? left : tile - skip;
                    noc_async_write(local, y.get_noc_addr(dest, skip), n);
                    local += n;
                    pos += n;
                    left -= n;
                }
            }
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
