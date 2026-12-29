// SPDX-License-Identifier: Apache-2.0
#include "mesh_sum.hpp"
#include "packet_send.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace sum32;

void kernel_main() {
    PacketSender<staging, burst, packet> out;
    namespace fab = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fab::RoutingPlaneConnectionManager;
    const uint32_t port = get_arg_val<uint32_t>(0), credit = get_arg_val<uint32_t>(1);
    const uint32_t commands = get_arg_val<uint32_t>(4);
#ifdef DP_INBOX
    const uint32_t targets = 5 + (commands + 1) / 2;
    size_t cursor = targets + 3;
#else
    size_t cursor = 5 + commands;
#endif
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& sender = connection.get(0).sender;
    const uint32_t headers = control() + 16384;
    constexpr uint32_t headers_live = send_batch > 2 ? send_batch : 2;
    constexpr uint32_t header_stride = 128;
    auto header_addr = [&](uint32_t i) { return headers + header_stride * (i % headers_live); };
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(header_addr(i)); };
    for (uint32_t i = 0; i < headers_live; ++i) {
        fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    }
    for (uint32_t i = 0; i < workers * 32; ++i) {
        words(control())[i] = 0;
    }
    const uint32_t fence = get_semaphore(0);
    noc_semaphore_inc(address(0, fence), 1);
    if (!port) {
        wait(fence, ports + workers);
        for (uint32_t i = 1; i < ports; ++i) {
            noc_semaphore_inc(address(i, fence), 1);
        }
        for (uint32_t w = 0; w < workers; ++w) {
            noc_semaphore_inc(worker(w, get_semaphore(1)), 1);
        }
    } else {
        wait(fence);
    }
    *words(get_semaphore(2)) = 1;
    header(0)->to_noc_unicast_atomic_inc({address(port ^ 2, credit), 1u});
    sender.wait_for_empty_write_slot();
    sender.send_payload_flush_blocking_from_address(headers, sizeof(PACKET_HEADER_TYPE));
    wait(credit);
    noc_semaphore_inc(address(port, credit), 0xffffffffu);

    const uint32_t inbox = get_write_ptr(remote);
#ifdef DP_INBOX
    // CB9 has the same base on ports and workers. Each destination worker
    // has already armed it before contributing to its own reduction tree.
    const uint32_t final_rows = get_write_ptr(9);
#endif
    uint32_t seq = 0;
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = live_rows(0);
#endif
    for (uint32_t half = 0; half < 2; ++half) {
        if (half) {
            // Every receiver has space for one pass of two rows per packet.
            // Release the second pass only after all workers report retirement.
            out.flush();
            noc_async_write_barrier();
            noc_semaphore_inc(address(0, get_semaphore(4)), 1);
            if (!port) {
                wait(get_semaphore(4), workers + ports);
                for (uint32_t i = 1; i < ports; ++i) {
                    noc_semaphore_inc(address(i, get_semaphore(4)), 1);
                }
            } else {
                wait(get_semaphore(4));
            }
            for (uint32_t i = 0; i < headers_live; ++i) {
                fab::fabric_set_unicast_route(header(i), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
            }
            header(0)->to_noc_unicast_atomic_inc({address(port ^ 2, get_semaphore(5)), 1u});
            sender.wait_for_empty_write_slot();
            sender.send_payload_flush_blocking_from_address(headers, sizeof(PACKET_HEADER_TYPE));
            wait(get_semaphore(5));
        }
        for (uint32_t k = 0; k < commands; ++k) {
#ifdef PREFILL_LENGTH_WORD
            const uint32_t word = command(k);
            if ((word >> 24) * rows >= valid) {
                continue;
            }
            const uint32_t code = word & 0xffffffu;
#else
            const uint32_t code = command(k);
#endif
#ifdef DP_INBOX
            const uint32_t start = code >> 8;
            if (start > DP_INBOX) {
                // All completed rows come after all one-hop reductions. Reuse
                // a header only when its previous send batch has been flushed.
                const uint32_t chip = get_arg_val<uint32_t>(targets + start - DP_INBOX - 1);
                for (uint32_t w = code & 7; w < workers; w += ports) {
                    const uint32_t owner = w % columns;
                    const auto destination = worker(owner, final_rows + (w / columns * 2 + half) * packet);
                    const auto signal = worker(owner, get_semaphore(3));
                    fab::fabric_set_unicast_route(header(seq), chip, get_arg_val<uint32_t>(3));
                    header(seq)->to_noc_fused_unicast_write_atomic_inc({destination, signal, 1u, true}, packet);
                    out.send(sender, header_addr(seq));
                    ++seq;
                    if (seq % send_batch == 0) {
                        out.flush();
                    }
                }
                continue;
            }
            constexpr uint32_t branch = 0, degree = 1;
#else
            const uint32_t start = (code >> 8) & 31;
            const uint32_t branch = (code >> 13) & 7, degree = code >> 16;
#endif
            for (uint32_t w = code & 7; w < workers; w += ports) {
                for (uint32_t j = 0; j < slots; ++j) {
                    const uint32_t target = start * slots + j * degree + branch;
                    const auto destination = worker(w, inbox + target * packet);
                    // All packets of this command take the same link to the same
                    // adjacent router. Its last flushed atomic also acknowledges
                    // the preceding writes. The stripe leader releases its peers.
                    const bool last = w + ports >= workers && j + 1 == slots;
                    const uint32_t flag = start * slots + branch;
                    if (last) {
                        const auto signal = worker(code & 7, arrived(flag));
                        header(seq)->to_noc_fused_unicast_write_atomic_inc({destination, signal, 1u, true}, packet);
                    } else {
                        header(seq)->to_noc_unicast_write({destination}, packet);
                    }
                    out.send(sender, header_addr(seq));
                    ++seq;
                    if (seq % send_batch == 0) {
                        out.flush();
                    }
                }
            }
        }
    }
    out.flush();
    noc_async_writes_flushed();
    connection.close();
    noc_async_atomic_barrier();
}
