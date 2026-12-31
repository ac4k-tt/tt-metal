// SPDX-License-Identifier: Apache-2.0
// Each projection worker gathers four X tiles and sends the same data
// to one or two readout workers. They own five tiles each.
#include "valid.h"
#include "quads.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    constexpr uint32_t x0 = get_compile_time_arg_val(2), y0 = get_compile_time_arg_val(3);
    constexpr uint32_t corners[8] = {
        get_compile_time_arg_val(4),
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),
        get_compile_time_arg_val(10),
        get_compile_time_arg_val(11)};
    constexpr auto xa = TensorAccessorArgs<12>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    constexpr uint32_t blocks = (T + 7) / 8;
    constexpr uint32_t tile = 4096;
    const uint32_t r = get_arg_val<uint32_t>(0);
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), tile);
    const auto wt = TensorAccessor(wa, get_common_arg_val<uint32_t>(1), tile);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), width);
    DeviceZoneScopedN("PR_ALL");
    Noc noc;
    experimental::CB rows(10);
    rows.reserve_back(blocks * 4);

    announce_epoch(r, corners, 4, 1950);
    cb_reserve_back(18, 1);
    // Every layer in a replay shares the same fixed-address control.
    const uint32_t valid = read_valid_rows<width, T>(ctrl, get_write_ptr(18));
    const bool short_slots = four_rows(valid);
    const uint32_t groups = short_slots ? T / 6 : T / 4;
    const uint32_t base = rows.get_write_ptr(), peer = get_write_ptr(20);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18)) = valid;
    cb_push_back(18, 1);
    // Zero holes before forwarding. Even one NaN in an absent token
    // could contaminate its neighbours through a zero selection weight.
    auto offset = [](uint32_t b, uint32_t j) { return ((b / 2) * 4 + j) * tile + (b % 2) * 2048u; };
    clear_quads<T, 0>(valid, r);
    noc.write_zeros_l1_barrier();
    // A four-row group issues at most 32 reads. Each group has its own
    // transaction ID, so there are never more than 32 outstanding per ID.
    // Set the tag once and account for all packets in that group together.
    static_assert(160 % NUM_DRAM_BANKS == 0);
    auto issue = [&](uint32_t b) { issue_quad<0, false>(x, base, valid, r, b); };
    constexpr uint32_t ahead = 2;
    if (valid) {
        auto* flag0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        noc_semaphore_wait_min(flag0, 1);
        const uint32_t cold = *flag0;
        wait_until_epoch(cold);
        { DeviceZoneScopedN("PR_Wenter"); }
        load_pair<0>(wt, r, get_write_ptr(11), [&]() {
            for (uint32_t b = 0; b < ahead && b < groups; ++b) {
                issue(b);
            }
        });
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
    }
    for (uint32_t b = 0; b < groups; ++b) {
        if (b + ahead < groups) {
            issue(b + ahead);
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier_with_trid(3 + b);
        cb_wait_front(19, b + 1);
        // Two four-token quads occupy the two row faces of the same
        // tile. The unused fourth quad on B8 was cleared above.
        if ((b & 1) || b + 1 == groups) {
            rows.push_back(4);
        }
        // One contiguous transfer per column tile and four-token group.
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t col = r * 4 + j, k = col / 5;
            const uint32_t dst = peer + (col % 5 * blocks) * tile + b * 2048;
            noc_async_write(
                base + offset(b, j), get_noc_addr(readout_x<true>(x0, k), readout_y<true>(y0, k), dst), 2048);
        }
        if (b + 1 < groups) {
            continue;
        }
        noc_async_write_barrier();
        {
            DeviceZoneScopedN("PR_ack");
        }
        for (uint32_t j = 0; j < 4;) {
            const uint32_t col = r * 4 + j, k = col / 5;
            const uint32_t count = (5 - col % 5 < 4 - j) ? 5 - col % 5 : 4 - j;
            noc_semaphore_inc(
                get_noc_addr(readout_x<true>(x0, k), readout_y<true>(y0, k), get_semaphore(1)), count * groups);
            j += count;
        }
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
