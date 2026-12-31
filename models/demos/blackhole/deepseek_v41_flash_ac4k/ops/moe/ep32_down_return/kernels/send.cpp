// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    using namespace flow;
    namespace fabric = tt::tt_fabric;
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    using Manager = fabric::RoutingPlaneConnectionManager;
    const auto inbox = TensorAccessor(partial, tensor(4), vec);
    const uint32_t p = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2), mesh_id = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4), team = get_arg_val<uint32_t>(5);
    const uint32_t ndest = get_arg_val<uint32_t>(6);
    size_t cursor = 7 + ndest;
    auto connection = Manager::build_from_args<Manager::BUILD_AND_OPEN_CONNECTION>(cursor, 1);
    auto& tx = connection.get(0).sender;
    auto header = [&](uint32_t i) { return reinterpret_cast<Header>(get_write_ptr(head) + i * 128); };
    const uint32_t flags = get_write_ptr(status), payload = get_write_ptr(staging);

    for (uint32_t t = 0; t < team * depth; t++) {
        *ptr(flags + t * 16) = 0;
    }
    *ptr(permissions()) = 0;
    if constexpr (NEARBY_RETURN) {
        *ptr(completed()) = 0;
        *ptr(drained()) = 0;
        for (uint32_t i = 0; i < reducers; i++) {
            *ptr(output_cmd(i)) = 0;
            noc_inline_dw_write(dest(i, final_ptr(p)), get_write_ptr(result_slots));
            noc_inline_dw_write(dest(i, output_credit(p)), 0);
        }
        noc_async_write_barrier();
    }
    signal(0, armed);
    if (p == 0) {
        wait(get_semaphore(armed), ports + reducers);
        for (uint32_t i = 1; i < ports; i++) {
            signal(i, start);
        }
        if constexpr (NEARBY_RETURN) {
            for (uint32_t i = 0; i < reducers; i++) {
                noc_semaphore_inc(dest(i, get_semaphore(results_ready)), 1);
            }
        }
        signal(1, credits_start);
    } else {
        wait(get_semaphore(start));
    }

    // One credit per origin, independent of whether the local chip will
    // send it any data. Both planes use the same permission.
    if (!(p & 1)) {
        for (uint32_t j = 0; j < ndest; j++) {
            auto h = header(j);
            fabric::fabric_set_unicast_route(h, get_arg_val<uint32_t>(7 + j) >> 8, mesh_id);
            h->to_noc_unicast_atomic_inc({owner(rank, credit), 1u});
            tx.wait_for_empty_write_slot();
            tx.send_payload_flush_blocking_from_address(get_write_ptr(head) + j * 128, sizeof(PACKET_HEADER_TYPE));
        }
    }
    for (uint32_t t = 0; t < team; t++) {
        noc_inline_dw_write(owner(first + t, flags), payload);
    }
    noc_async_write_barrier();
    for (uint32_t t = 0; t < team; t++) {
        noc_semaphore_inc(owner(first + t, get_semaphore(can_write)), 1);
    }

    // For nearby reduction, closer groups carry more vectors. Y
    // producers are sorted from farthest to nearest. Smooth weighted
    // round robin gives them 2:4:5:6 or 4:5:6 turns respectively.
    // Every nonempty input gets service, even on skewed routes.
    static constexpr uint8_t four[] = {3, 2, 1, 0, 3, 2, 1, 3, 2, 3, 1, 2, 3, 0, 1, 2, 3};
    static constexpr uint8_t three[] = {2, 1, 0, 2, 1, 0, 2, 1, 2, 0, 1, 2, 0, 1, 2};
    const uint32_t period = !balance_return_queues ? team : team == 4 ? sizeof(four) : team == 3 ? sizeof(three) : team;
    constexpr uint32_t batch = PACKET_RUN;
    uint32_t tail[maxteam] = {}, cursor_p = 0, left = team;
    uint32_t map[batch], commands[batch];
    auto post = [&](uint32_t entry, uint32_t cmd, uint32_t hdr, uint32_t c) {
        const uint32_t page = cmd & 65535, row = page / 6, peer = (cmd >> 16) & 255;
        auto event = dest(row % reducers, counter(row));
        const uint32_t amount = ready_word(page, p & 1);
        auto h = header(hdr);
        fabric::fabric_set_unicast_route(h, peer, mesh_id);
        const uint32_t physical = page_id(page, p & 1);
        const auto dst =
            inbox.get_noc_addr(c ? second_half_page(physical) : physical, c * half, fabric::edm_to_local_chip_noc);
        // Both halves traverse the same ordered route. Flush earlier writes
        // at the receiver before incrementing that token's counter.
        if (c == 0) {
            h->to_noc_unicast_write({dst}, half);
        } else {
            h->to_noc_fused_unicast_write_atomic_inc({dst, event, amount, true}, half);
        }
        tx.wait_for_empty_write_slot();
        tx.send_current_slot_non_blocking(payload + entry * vec + c * half, half, get_write_ptr(head) + hdr * 128);
    };

    const auto output = TensorAccessor(result, tensor(5), half);
    auto send_results = [&]() {
        uint32_t posted = 0;
        for (uint32_t i = 0; i < reducers; i++) {
            auto* flag = ptr(output_cmd(i));
            const uint32_t task = *flag;
            if (!task) {
                continue;
            }
            const uint32_t peer = (task >> 16) & 255;
            if (!(*ptr(permissions()) & (1u << peer))) {
                continue;
            }
            *flag = 0;
            auto h = header(i);
            fabric::fabric_set_unicast_route(h, peer, mesh_id);
            auto dst = output.get_noc_addr(task & 65535, 0, fabric::edm_to_local_chip_noc);
            h->to_noc_fused_unicast_write_atomic_inc({dst, addr(0, completed()), 1u, true}, half);
            tx.wait_for_empty_write_slot();
            tx.send_current_slot_non_blocking(
                get_write_ptr(result_slots) + i * half, half, get_write_ptr(head) + i * 128);
            posted |= 1u << i;
        }
        if (posted) {
            noc_async_writes_flushed();
            for (uint32_t i = 0; i < reducers; i++) {
                if (posted & (1u << i)) {
                    noc_semaphore_inc(dest(i, output_credit(p)), 1);
                }
            }
        }
    };
    // Give ready final rows one pass before each partial-sum group. The
    // FP32 queues retain their independent round-robin progress.
    while (left || (NEARBY_RETURN && *ptr(drained()) < reducers)) {
        if constexpr (NEARBY_RETURN) {
            send_results();
            if (!left) {
                continue;
            }
        }
        uint32_t got = 0, empty = 0;
        while (got < batch && empty < period) {
            const uint32_t i = !balance_return_queues ? cursor_p
                               : team == 4            ? four[cursor_p]
                               : team == 3            ? three[cursor_p]
                                                      : cursor_p;
            cursor_p = cursor_p + 1 == period ? 0 : cursor_p + 1;
            uint32_t entry = i * depth + tail[i];
            auto* flag = ptr(flags + entry * 16);
            uint32_t code = *flag;
            // Keep the queue head and rotate to another producer when
            // this particular destination has not yet armed its counters.
            if (!code || (code != terminal && !(*ptr(permissions()) & (1u << ((code >> 16) & 255))))) {
                ++empty;
                continue;
            }
            *flag = 0;
            if (code == terminal) {
                --left;
                ++empty;
                continue;
            }
            empty = 0;
            map[got] = entry;
            commands[got] = code;
            post(entry, code, got, 0);
            ++got;
            tail[i] = (tail[i] + 1) % depth;
        }
        if (!got) {
            continue;
        }
        // Interleave first halves from nonempty queues, then their second
        // halves. Keep the L1 slots owned until the sender has drained them.
        for (uint32_t j = 0; j < got; j++) {
            post(map[j], commands[j], batch + j, 1);
        }
        noc_async_writes_flushed();
        for (uint32_t j = 0; j < got; j++) {
            uint32_t member = map[j] / depth;
            uint32_t dest_core = ports + first + member;
            noc_semaphore_inc(addr(dest_core, get_semaphore(returned)), 1);
        }
    }
    // The permutation is bijective. Each original owner receives exactly
    // one completion per input position, including locally produced rows.
    if (NEARBY_RETURN && !p) {
        wait(completed(), rows);
    }
    connection.close();
    noc_async_full_barrier();
}
