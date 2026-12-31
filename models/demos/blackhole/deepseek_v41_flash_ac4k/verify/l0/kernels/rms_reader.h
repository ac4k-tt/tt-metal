// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "slot_control.h"
#include "stage_layout.h"

template <uint32_t C = 0, uint32_t A = 0, uint32_t Scratch = 13>
inline void rms_reader() {
    constexpr uint32_t capacity = get_compile_time_arg_val(C + 0);
    constexpr auto ca = TensorAccessorArgs<C + 6>();
    constexpr auto ia = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(A + 0), get_compile_time_arg_val(C + 1));
    const auto inverse = TensorAccessor(ia, get_common_arg_val<uint32_t>(A + 1), 128);
    const uint32_t buf = get_write_ptr(Scratch);
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(ctrl.get_noc_addr(1), buf, 128);
    noc_async_read_barrier();
    decode_slots<capacity, true>(header);
    const uint32_t live = header[3] <= capacity ? header[3] : 0;
    for (uint32_t t = 0; t < live; ++t) {
        const uint32_t id = header[8 + t] < 129280 ? header[8 + t] : 0;
        noc_async_read(inverse.get_noc_addr(id / 32) + (id & 16) * 4, buf + 128 + t * 64, 64);
    }
    cb_reserve_back(stage_cb::inverse, 1);
    auto* inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(stage_cb::inverse));
    noc_async_read_barrier();
    for (uint32_t t = 0; t < capacity; ++t) {
        const uint32_t id = header[8 + t] < 129280 ? header[8 + t] : 0;
        const uint32_t pos = 32 + t * 16 + (id & 15);
        inv[(t / 16) * 512 + (t % 16) * 16] = t < live ? header[pos] : 0;
    }
    // BRISC sends to the post cores independently. Keep the norm traffic
    // off the NoC1 rectangles while embedding is multicasting to them.
    const uint32_t src = get_write_ptr(stage_cb::inverse);
    cb_push_back(stage_cb::inverse, 1);
    constexpr uint32_t left = get_compile_time_arg_val(C + 2), right = get_compile_time_arg_val(C + 3);
    constexpr uint32_t y = get_compile_time_arg_val(C + 4);
    constexpr uint32_t height = get_compile_time_arg_val(C + 5);
    const uint32_t ready = get_semaphore(4);
    // Two contiguous RMSNorm rectangles on NoC0. Only the left faces
    // supply the column broadcasts.
    for (uint32_t f = 0; f < (capacity + 15) / 16; ++f) {
        const uint32_t addr = src + f * 2048;
        noc_async_write_multicast(
            addr, get_noc_multicast_addr(left, y, left + 3, y + height - 1, addr), 1024, 4 * height);
        noc_async_write_multicast(
            addr, get_noc_multicast_addr(right, y, right + 3, y + height - 1, addr), 1024, 4 * height);
    }
    noc_async_write_barrier();
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 1);
    noc_semaphore_set_multicast(ready, get_noc_multicast_addr(left, y, left + 3, y + height - 1, ready), 4 * height);
    noc_semaphore_set_multicast(ready, get_noc_multicast_addr(right, y, right + 3, y + height - 1, ready), 4 * height);
    noc_async_write_barrier();
}
