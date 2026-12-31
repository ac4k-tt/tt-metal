// SPDX-License-Identifier: Apache-2.0
// Two workers per physical token. Each copies four complete head prefixes
// and writes the same 32-column half of all eight rotated tails.
#include "api/dataflow/dataflow_api.h"
#include "control.hpp"

void kernel_main() {
    [[maybe_unused]] constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t control_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t page = get_compile_time_arg_val(2);
    constexpr auto heads_args = TensorAccessorArgs<3>();
    constexpr auto ctrl_args = TensorAccessorArgs<heads_args.next_compile_time_args_offset()>();
    constexpr auto compact_args = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();
#ifdef TILED_HEADS
    const auto heads = TensorAccessor(heads_args, get_common_arg_val<uint32_t>(0), 2048);
#else
    const auto heads = TensorAccessor(heads_args, get_common_arg_val<uint32_t>(0), 1024);
#endif
    const auto ctrl = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(1), control_bytes);
    const auto compact = TensorAccessor(compact_args, get_common_arg_val<uint32_t>(2), page);
    const auto worker = get_arg_val<uint32_t>(0);
    const auto t = worker / 2, half = worker % 2;
    cb_reserve_back(5, 1);
    const uint32_t buf = get_write_ptr(5);
    noc_async_read(ctrl.get_noc_addr(0), buf, 128);
#ifdef TILED_HEADS
    // Read four heads and their alignment partners. The second group
    // ends at head 16, which starts a new pair of faces.
#ifdef DRAFT_THREE_QUERIES
    constexpr uint32_t users = rows / 6;
    const uint32_t batch = (t / (3 * users)) * users + t % users;
    const uint32_t start = (t / users % 3) * 8 + 4 * half;
#else
    const uint32_t batch = t, start = 4 * half;
#endif
    const uint32_t offset = (start / 16) * 1024 + (start % 16) * 32;
    for (uint32_t j = 0; j < 14; ++j) {
        const auto page = heads.get_noc_addr(batch * 16 + j);
        const uint32_t dst = buf + 128 + j * 384;
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(page + offset + f * 512, dst + f * 192, start == 12 ? 128 : 192);
            if (start == 12) {
                noc_async_read(page + 1024 + f * 512, dst + f * 192 + 128, 64);
            }
        }
    }
#else
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read(heads.get_noc_addr((4 * half + 1 + i) * rows + t), buf + 128 + 896 * i, 896);
    }
#endif
    noc_async_read_barrier();
    const auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    const bool active = ao_active(header, t);
    // A rotation of the physical row numbers places a lone active
    // slot first. The next two inactive rows fill its tile with zeroes.
    const uint32_t slot = ao_single_slot<rows / 6>(header);
    const uint32_t dest = (t + rows - slot * 6) % rows;
    const bool needed = slot == rows / 6 || dest < 8;
    const uint32_t zero = buf + 128 + 896 * 4;
    if (needed && !active) {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
        for (uint32_t i = 0; i < 8; i++) {
            p[i] = 0;
        }
    }
    constexpr uint32_t local_heads = 4;
    const auto head_offset = [&](uint32_t h) { return (dest >> 3) * 81920 + h * 8192; };
    const auto write_row = [&](uint32_t h, uint32_t j, uint32_t src, uint32_t stride) {
        const uint32_t index = head_offset(h) + j * 512 + (dest & 7) * 32;
        const auto dst = compact.get_noc_addr(index / page) + index % page;
        noc_async_write_one_packet(active ? src : zero, dst, 32);
        noc_async_write_one_packet(active ? src + stride : zero, dst + 256, 32);
    };
    if (needed) {
        for (uint32_t i = 0; i < local_heads; ++i) {
            const uint32_t h = 4 * half + 1 + i;
#pragma GCC unroll 2
            for (uint32_t j = 0; j < 14; ++j) {
#ifdef TILED_HEADS
                write_row(h, j, buf + 128 + j * 384 + (i + 1) * 32, 192);
#else
                write_row(h, j, buf + 128 + 896 * i + 64 * j, 32);
#endif
            }
        }
        cb_wait_front(4, 1);
        const uint32_t rotated_src = get_read_ptr(4) + 32;
        constexpr uint32_t face_bytes = 512;
        for (uint32_t h = 1; h <= 8; ++h) {
            write_row(h, 14 + half, rotated_src + (h - 1) * 32, face_bytes);
        }
    } else {
        // The downstream workers still expect every rotation notification.
        cb_wait_front(4, 1);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 16; ++i) {
        const auto xy = get_common_arg_val<uint32_t>(3 + ((i + worker) & 15));
        noc_semaphore_inc(get_noc_addr(xy & 65535, xy >> 16, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
}
