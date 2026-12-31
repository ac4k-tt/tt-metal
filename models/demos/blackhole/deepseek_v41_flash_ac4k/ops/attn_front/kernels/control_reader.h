// SPDX-License-Identifier: Apache-2.0
#include "chunk.h"
#include "valid.h"
#include "api/debug/kernel_profiler.hpp"

inline void control_reader() {
    constexpr uint32_t T = get_compile_time_arg_val(AF_A_CT + 0), x = get_compile_time_arg_val(AF_A_CT + 1),
                       y = get_compile_time_arg_val(AF_A_CT + 2);
    constexpr uint32_t tail = get_compile_time_arg_val(AF_A_CT + 3), lx = get_compile_time_arg_val(AF_A_CT + 4),
                       ly = get_compile_time_arg_val(AF_A_CT + 5);
    constexpr uint32_t rx = get_compile_time_arg_val(AF_A_CT + 6), ry = get_compile_time_arg_val(AF_A_CT + 7);
    [[maybe_unused]] constexpr uint32_t mask_slot = 11;
    constexpr auto ca = TensorAccessorArgs<AF_A_CT + 11>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(AF_A_ARGS + 0), 128);
    cb_reserve_back(12, 1);
    // The first call in each replay always refreshes this private L1
    // word. Later programs on the same CQ see the completed store.
    const uint32_t live = read_valid_rows<128, T>(ctrl, get_write_ptr(12));
    const uint32_t status = get_semaphore(9);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(status), live + 1);
    auto send = [&](uint32_t start_x, uint32_t start_y, uint32_t w, uint32_t h) {
        noc_semaphore_set_multicast(
            status, get_noc_multicast_addr(start_x + w - 1, start_y + h - 1, start_x, start_y, status), w * h);
    };
    send(x, y, 4, 4);
    send(tail, y, 4, 3);
    send(tail - 1, y + 6, 1, 4);
    if (AF_STAGE_WA || (AF_COMPRESSION && source_enabled())) {
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t sx = get_arg_val<uint32_t>(3 + 2 * j), sy = get_arg_val<uint32_t>(4 + 2 * j);
            send(sx, sy, j == 3 ? 4 : 1, j == 3 ? 1 : 4);
        }
    }
    if constexpr (AF_HOLD_QKV) {
        // No sender of this counter depends on a QKV worker. Finish
        // publishing the input mask before waiting for their 32 acks.
        noc_async_write_barrier();
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(wa_arrival())), 32);
    }
    send(lx, ly, 7, 4);
    send(rx, ry, 4, 7);
    noc_async_write_barrier();
    {
        DeviceZoneScopedN("AF_CONTROL");
    }
}
