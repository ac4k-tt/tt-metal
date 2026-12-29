// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "quads.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t tile = 4096;
    const uint32_t r = get_arg_val<uint32_t>(0);
    Noc noc;
    experimental::CB ones(12), select(13), partial(17);
    DeviceZoneScopedN("PW_ALL");
    // Clear local constants while the reader fetches the control header.
    ones.reserve_back(1);
    select.reserve_back(5);
    noc.async_write_zeros(ones, tile, {.offset_bytes = 0});
    noc.async_write_zeros(select, 5 * tile, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    // On the fused path use the second NoC for the weight stream.
    constexpr auto wa = TensorAccessorArgs<1>();
#ifdef FFN_FULL_ROWS
    constexpr bool short_slots = false;
    cb_reserve_back(11, 16);
    const auto weight = TensorAccessor(wa, get_common_arg_val<uint32_t>(0), tile);
    load_full_columns<1>(weight, r, get_write_ptr(11));
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
    cb_push_back(11, 16);
#else
    const uint32_t xbase = get_write_ptr(10);
    uint32_t live = 0;
    uint32_t quads = T / 4;
    bool short_slots = false;
    cb_wait_front(18, 1);
    live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(18));
    short_slots = four_rows(live);
    if (short_slots) {
        quads = T / 6;
    }
    cb_reserve_back(19, T / 4);
    clear_quads<T, 1>(live, r);

    constexpr auto xa = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(1), tile);
    cb_reserve_back(11, 12);
    if (!live) {
        experimental::CB weights(11);
        noc.async_write_zeros(weights, 12 * tile, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
    } else {
        const auto weight = TensorAccessor(wa, get_common_arg_val<uint32_t>(0), tile);
        auto* flag0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        noc_semaphore_wait_min(flag0, 1);
        const uint32_t cold = *flag0;
        wait_until_epoch(cold);
        {
            DeviceZoneScopedN("PW_Wenter");
        }
        load_pair<1>(weight, r, get_write_ptr(11), [&]() { issue_quad<1, false>(x, xbase, live, r, 0); });
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
    }
    cb_push_back(11, 12);
    for (uint32_t b = 1; b < quads; ++b) {
        noc_async_read_barrier();
        cb_push_back(19, 1u);
        issue_quad<1, false>(x, xbase, live, r, b);
    }
    noc_async_read_set_trid(0);
#endif
    auto* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones.get_write_ptr());
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(select.get_write_ptr());
    for (uint32_t i = 0; i < 32; ++i) {
        o[(i / 16 * 2 + 1) * 256 + i % 16 * 16 + 8] = 0x3f800000;
    }
    for (uint32_t t = 0; t < 8; ++t) {
        for (uint32_t stream = 0; stream < 4; ++stream) {
            const uint32_t col = 4 * t + stream;
            const uint32_t word = col / 16 * 256 + t * 16 + col % 16;
            s[stream * 1024 + word] = s[4 * 1024 + word] = 0x3f800000;
        }
    }
    ones.push_back(1);
    select.push_back(5);
#ifndef FFN_FULL_ROWS
    for (uint32_t b = quads > 1 ? quads - 1 : 0; b < quads; ++b) {
        noc_async_read_barrier();
        cb_push_back(19, 1);
    }

#endif
    // Eight partials per page, preserving the reduction order.
    const uint32_t off = r / 8 * tile + (r % 8 / 4) * 2048 + r % 4 * 256;
    for (uint32_t q = 0; q < T / 4; ++q) {
        const uint32_t span = short_slots ? 3 : 2;
        if (q % span == 0) {
            partial.wait_front(1);
        }
        const uint32_t id = q;
        const uint32_t x = get_arg_val<uint32_t>(1 + 2 * id), y = get_arg_val<uint32_t>(2 + 2 * id);
        const uint32_t dst = get_write_ptr(1) + off;
        // Two four-row slots occupy input rows 0..7 and physical
        // output rows 0..3,6..9. The sink masks out positions 4,5,10,11.
        const uint32_t shift = short_slots ? (q % 3 == 0 ? 0 : q % 3 == 1 ? 2 : 6) : (q % span) * 4;
        const uint32_t src = partial.get_read_ptr() + shift * 64;
        noc_async_write(src, get_noc_addr(x, y, dst), 256);
        noc_async_write(src + 1024, get_noc_addr(x, y, dst + 1024), 256);
        if ((q + 1) % span == 0 || q + 1 == T / 4) {
            // All consumers of this tile may proceed after their source is retired.
            noc_async_write_barrier();
            partial.pop_front(1);
            for (uint32_t a = q - q % span; a <= q; ++a) {
                const uint32_t tag = a;
                const uint32_t xx = get_arg_val<uint32_t>(1 + 2 * tag);
                const uint32_t yy = get_arg_val<uint32_t>(2 + 2 * tag);
                noc_semaphore_inc(get_noc_addr(xx, yy, get_semaphore(0)), 1);
            }
        }
    }
    noc_async_atomic_barrier();
}
