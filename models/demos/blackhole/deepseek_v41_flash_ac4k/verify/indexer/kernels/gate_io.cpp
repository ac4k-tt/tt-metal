// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "gate_stripes.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

void kernel_main() {
    constexpr uint32_t which = get_compile_time_arg_val(0), count = get_compile_time_arg_val(1);
    constexpr auto src_arg = TensorAccessorArgs<2>();
#ifndef STRIPE_GATE
    const auto src = TensorAccessor(src_arg, get_common_arg_val<uint32_t>(0), 2048);
#endif
    cb_reserve_back(which, 160);
    const uint32_t base = get_write_ptr(which);
    constexpr uint32_t query_writers = 64;
    const uint32_t delay = get_common_arg_val<uint32_t>(3);
#ifdef EARLY_H
    // h is already resident at entry. Only the Wg reader consumes the
    // 32 staged weight stripes. Leave the math thread's two CB waits intact.
    static_assert(which == 0);
#else
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 32);
#endif
#ifdef STRIPE_GATE
    static_assert(which == 1);
    using Stripe = indexer::GateStripe<STRIPE_GATE == 1>;
    constexpr uint32_t parts = Stripe::panels;
#else
    constexpr uint32_t parts = 10;
#endif
    auto issue = [&](uint32_t part) {
        noc_async_read_set_trid(part + 1);
#ifdef STRIPE_GATE
        const Stripe stripe(part);
        const uint32_t src_ptr = get_write_ptr(10) + stripe.offset * 2048;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t xy = get_arg_val<uint32_t>(5 + stripe.worker(b));
            noc_async_read_one_packet(
                safe_get_noc_addr(xy >> 8, xy & 255, src_ptr), base + stripe.tile(b) * 2048, stripe.count * 2048);
        }
#else
        for (uint32_t i = 16 * part; i < 16 * (part + 1); ++i) {
            if constexpr (which == 1) {
                const uint32_t worker = (i / 40) * 8 + (i & 7);
                const uint32_t xy = get_arg_val<uint32_t>(5 + worker);
                const uint32_t addr = get_write_ptr(10) + ((i / 8) % 5) * 2048;
                noc_async_read_one_packet(safe_get_noc_addr(xy >> 8, xy & 255, addr), base + i * 2048, 2048);
            } else {
                noc_async_read_one_packet(src.get_noc_addr(i), base + i * 2048, 2048);
            }
        }
#endif
    };
    // At most one transaction ID per complete panel.
    const uint32_t requested = get_common_arg_val<uint32_t>(5);
    const uint32_t window = requested < parts ? requested : parts;
    for (uint32_t i = 0; i < window; ++i) issue(i);
    for (uint32_t part = 0; part < parts; ++part) {
        noc_async_read_barrier_with_trid(part + 1);
#ifdef STRIPE_GATE
        for (uint32_t i = 0; i < Stripe(part).count; ++i) cb_push_back(which, 8);
#else
        cb_push_back(which, 16);
#endif
        if (part + window < parts)
            issue(part + window);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    // A receiver can observe the gate notification as soon as it
    // observes wave one. Publish the latter once, after all 64 fences.
    const uint32_t first = get_semaphore(2);
    auto* first_count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first);
    auto first_destination = [&]() {
        // NoC1 walks the rectangle in the opposite direction.
        constexpr uint32_t a = NOC_INDEX ? 2 : 0, b = 2 - a;
        return get_noc_multicast_addr(
            get_arg_val<uint32_t>(a),
            get_arg_val<uint32_t>(a + 1),
            get_arg_val<uint32_t>(b),
            get_arg_val<uint32_t>(b + 1),
            get_semaphore(0));
    };
    [[maybe_unused]] auto publish = [&]() {
        noc_semaphore_wait(first_count, query_writers);
        noc_semaphore_set(first_count, 1);
        noc_semaphore_set_multicast(first, first_destination(), get_arg_val<uint32_t>(4));
        noc_async_write_barrier();
    };
    if constexpr (which == 0) {
        publish();
        // Only this local sentinel exceeds the final writer count.
        // Do not let NoC0 reuse the source or overtake NoC1 at peers.
        noc_semaphore_set(first_count, query_writers + 1);
    }
    if constexpr (which == 1) {
        constexpr auto out_arg = TensorAccessorArgs<src_arg.next_compile_time_args_offset()>();
        const auto out = TensorAccessor(out_arg, get_common_arg_val<uint32_t>(2), 2048);
        cb_wait_front(16, 1);
        noc_async_write_one_packet(get_read_ptr(16), out.get_noc_addr(0), 2048);
        // QR producers multicast to subrectangles on NoC0. Wait for every
        // head to consume its last QR panel before the overlapping full-grid
        // NoC0 multicast. The NoC1 publisher signals this after the first
        // query pair has reached all consumers. Gate math still overlaps QR.
        noc_semaphore_wait(first_count, query_writers + 1);
        if constexpr (count > 0) {
            const uint64_t group = get_noc_multicast_addr(
                get_arg_val<uint32_t>(0),
                get_arg_val<uint32_t>(1),
                get_arg_val<uint32_t>(2),
                get_arg_val<uint32_t>(3),
                get_common_arg_val<uint32_t>(4));
            noc_async_write_multicast(get_read_ptr(16), group, 2048, get_arg_val<uint32_t>(4));
        }
        noc_async_write_barrier();
        if constexpr (count > 0) {
            const uint32_t ready = get_semaphore(0);
#ifdef NOTIFY_GATE_COPY
            // The first signal and the multicast of G have both retired.
            // Sem0 on this core counts the final Q writes, so reuse the
            // now idle first counter as the multicast payload instead.
            auto* final_q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
            const bool early = *final_q != query_writers;
            if (early) {
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first), 2);
                noc_semaphore_set_multicast(first, first_destination(), get_arg_val<uint32_t>(4));
                noc_async_write_barrier();
            }
#endif
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), query_writers);
            // Release scores after the last head's write fence and gate packet.
#ifdef NOTIFY_GATE_COPY
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 3);
#elif defined(STREAM_QUERY)
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 2);
#else
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 1);
#endif
            const uint64_t rectangle = get_noc_multicast_addr(
                get_arg_val<uint32_t>(0),
                get_arg_val<uint32_t>(1),
                get_arg_val<uint32_t>(2),
                get_arg_val<uint32_t>(3),
                ready);
            noc_semaphore_set_multicast(ready, rectangle, get_arg_val<uint32_t>(4));
            noc_async_write_barrier();
        }
    }
}
