// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), width = get_compile_time_arg_val(1);
    constexpr auto xa = TensorAccessorArgs<3>();
    constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ya.next_compile_time_args_offset()>();
    const uint32_t layer = get_arg_val<uint32_t>(0), row = get_arg_val<uint32_t>(1);
    const uint32_t user = row / width, current = row % width;
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(layer), 2048);
    const auto cache = TensorAccessor(ya, get_common_arg_val<uint32_t>(3 + layer), 2048);
    const uint32_t tmp = get_write_ptr(4);
    const uint32_t src = (row / 16) * 1024 + row % 16 * 32;
    const uint32_t scratch = tmp + 1024 + (src & 63);
    for (uint32_t j = current; j < width; ++j) {
        const auto idx = TensorAccessor(ia, get_common_arg_val<uint32_t>(6 + j), 4 * rows);
        noc_async_read(idx.get_noc_addr(0), tmp + 128 * j, 4 * rows);
    }
    for (uint32_t j = 0; j < 14; ++j) {
        const uint64_t origin = x.get_noc_addr(j) + src;
        noc_async_read(origin, scratch + 128 * j, 32);
        noc_async_read(origin + 512, scratch + 128 * j + 64, 32);
    }
    noc_async_read_barrier();
#ifdef DRAFT_ACTIVITY
    // Step zero has one entry per slot, even for a shortened offer.
    // Its mask is the authoritative Verify activity for all three layers.
    if (layer == 0 && row == 0) {
        constexpr auto aa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
        const auto activity = TensorAccessor(aa, get_common_arg_val<uint32_t>(6 + width), 128);
        const auto* starts = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tmp);
        uint32_t mask = 0;
        for (uint32_t u = 0; u < rows / width; ++u) {
            mask |= (starts[u * width] != 0xffffffffu) << u;
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp + 896) = mask;
        noc_async_write_one_packet(tmp + 896, activity.get_noc_addr(0), 4);
    }
#endif
    // The last occurrence of a valid slot wins, even during zero-filled warmup.
    auto get_index = [&](uint32_t j) {
        const auto* ix = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tmp + 128 * j);
        return ix[user * width + j];
    };
    const uint32_t index = get_index(current);
    bool live = index != 0xffffffffu;
    for (uint32_t j = current + 1; j < width; ++j) {
        live = live && index != get_index(j);
    }
    const uint32_t start = 16 * (user * 6 + index / 32);
    const uint32_t offset = ((index / 16) % 2) * 1024 + (index % 16) * 32;
    auto write = [&](uint32_t j, uint32_t buf, uint32_t increment) {
        const uint64_t dest = cache.get_noc_addr(start + j) + offset;
        noc_async_write(buf, dest, 32);
        noc_async_write(buf + increment, dest + 512, 32);
    };
    if (live) {
        for (uint32_t j = 0; j < 14; ++j) {
            write(j, scratch + 128 * j, 64);
        }
    }
    cb_wait_front(2, 2);
    if (live) {
        for (uint32_t j = 0; j < 2; ++j) {
            write(14 + j, get_read_ptr(2) + j * 2048 + src, 512);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(2, 2);
}
