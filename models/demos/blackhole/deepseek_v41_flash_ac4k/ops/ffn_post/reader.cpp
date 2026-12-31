// SPDX-License-Identifier: Apache-2.0
#include "group.h"

void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<5>();
    constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), 4096);
    const auto y = TensorAccessor(ya, get_common_arg_val<uint32_t>(1), 2048);
    const uint32_t t0 = get_arg_val<uint32_t>(0), col = get_arg_val<uint32_t>(1), rot = get_arg_val<uint32_t>(2);
    const uint32_t yoff = (t0 / 16) * 1024 + (t0 % 16) * 32;
    cb_reserve_back(3, 1);
    cb_reserve_back(1, N);
    const uint32_t base = get_write_ptr(1), tmp = get_write_ptr(3);
    DeviceZoneScopedN("FP_INPUT");
    constexpr uint32_t policy = get_compile_time_arg_val(3);
    constexpr uint32_t early_y = policy == 9 ? 2 : policy >= 10 ? N : 0;
    // Y_F is complete before dispatch. Its four rows are always in bounds,
    // even when a slot is empty. The masked expand below ignores inactive values.
    if constexpr (early_y) {
        const uint64_t first = y.get_noc_addr(col) + yoff;
        noc_async_read_one_packet_set_state(first, 128);
        for (uint32_t j = 0; j < early_y; ++j) {
            noc_async_read_set_trid(1 + j);
            const uint32_t addr = uint32_t(first) + ((j + rot) % N) * 2048;
            noc_async_read_one_packet_with_state(addr, tmp + j * 256);
            noc_async_read_one_packet_with_state(addr + 512, tmp + j * 256 + 128);
        }
    }
    zero_state(base);
    for (uint32_t j = 0; j < N; ++j) clear_half(base + j * 4096 + 2048);
    cb_wait_front(4, 1);
    const uint32_t live = valid_mask(get_read_ptr(4) + 2048, t0);
    {
        DeviceZoneScopedN("FP_HEADER");
    }
    if (live != 15) {
        for (uint32_t j = 0; j < N; ++j) clear_half(base + j * 4096);
    }
    noc_async_write_barrier();

    static_assert(160 % NUM_DRAM_BANKS == 0);
    auto issue = [&](uint32_t j) {
        noc_async_read_set_trid(1 + j);
        const uint32_t tile = col + ((j + rot) % N) * 8;
        const uint64_t addr = y.get_noc_addr(tile) + yoff;
        if constexpr (get_compile_time_arg_val(3) >= 2 && get_compile_time_arg_val(3) <= 5) {
            noc_async_read_one_packet_set_state<true>(addr, 128, col % 4);
            noc_async_read_one_packet_with_state(uint32_t(addr), tmp + j * 256);
            noc_async_read_one_packet_with_state(uint32_t(addr) + 512, tmp + j * 256 + 128);
        } else if (j >= early_y) {
            noc_async_read_one_packet(addr, tmp + j * 256, 128);
            noc_async_read_one_packet(addr + 512, tmp + j * 256 + 128, 128);
        }
        if constexpr (policy == 7 || policy == 8 || policy == 12 || policy >= 15) {
            // Packed producer layout [1,1,4R,D]. A pair of slots has
            // masks 0xf, 0x3, 0xc or 0 at four-row boundaries.
            if (!live)
                return;
            const uint32_t start = live == 12 ? 512 : 0;
            const uint64_t p = x.get_noc_addr((t0 / 8) * 160 + tile) + (t0 % 8) * 512 + start;
            noc_async_read_one_packet_set_state<true>(p, live == 15 ? 1024 : 512, col % 4);
            const uint32_t dest = base + j * 4096 + start;
            noc_async_read_one_packet_with_state(uint32_t(p), dest);
            noc_async_read_one_packet_with_state(uint32_t(p) + 1024, dest + 1024);
            return;
        }
        const uint64_t page = x.get_noc_addr(t0 * 160 + tile);
        if constexpr (use_vc)
            noc_async_read_one_packet_set_state<true>(page, 256, col % 4);
        else
            noc_async_read_one_packet_set_state(page, 256);
#pragma GCC unroll 4
        for (uint32_t tl = 0; tl < 4; ++tl) {
            if (!(live & (1 << tl)))
                continue;
            const uint32_t src = uint32_t(page) + tl * (160 / NUM_DRAM_BANKS) * 4096;
            const uint32_t dst = base + j * 4096 + tl * 256;
            noc_async_read_one_packet_with_state(src, dst);
            noc_async_read_one_packet_with_state(src + 1024, dst + 1024);
        }
    };
    // Group adjacent X_A requests by physical row. Each pair still publishes
    // two independent CB pages. An odd final page uses the ordinary path.
    auto issue_pair = [&](uint32_t j) {
        if (j + 1 == N) {
            issue(j);
            return;
        }
        const uint64_t page = x.get_noc_addr(t0 * 160 + col + 8 * j);
        noc_async_read_one_packet_set_state<true>(page, 256, col % 4);
#pragma GCC unroll 4
        for (uint32_t tl = 0; tl < 4; ++tl) {
            if (!(live & (1 << tl)))
                continue;
#pragma GCC unroll 2
            for (uint32_t k = 0; k < 2; ++k) {
                noc_async_read_set_trid(1 + j + k);
                const uint32_t src = uint32_t(page) + (tl * (160 / NUM_DRAM_BANKS) + k) * 4096;
                const uint32_t dst = base + (j + k) * 4096 + tl * 256;
                noc_async_read_one_packet_with_state(src, dst);
                noc_async_read_one_packet_with_state(src + 1024, dst + 1024);
            }
        }
    };
    constexpr uint32_t ahead = stream ? get_compile_time_arg_val(4) : N;
    if constexpr (policy == 11)
        issue_pair(0);
    else
        for (uint32_t j = 0; j < ahead; ++j) issue(j);
    if constexpr (!stream)
        noc_async_read_barrier();
    for (uint32_t j = 0; j < N; ++j) {
        if constexpr (stream)
            noc_async_read_barrier_with_trid(j + 1);
        {
            DeviceZoneScopedN("FP_DATA");
        }
        if constexpr (policy == 11) {
            if (!(j & 1) && j + 2 < N)
                issue_pair(j + 2);
        } else if (j + ahead < N)
            issue(j + ahead);
        if constexpr (!read_only) {
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t tl = 0; tl < 4; ++tl) {
                    if (!(live & (1 << tl)))
                        continue;
                    auto src = reinterpret_cast<Words>(tmp + 256 * j + h * 128 + tl * 32);
                    auto dst = reinterpret_cast<Words>(base + 4096 * j + 2048 + h * 1024 + tl * 64);
                    uint32_t words[8];
#pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8; ++i) words[i] = src[i];
#pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8; ++i) {
                        dst[2 * i] = words[i] << 16;
                        dst[2 * i + 1] = words[i] & 0xffff0000;
                    }
                }
            }
        }
        if constexpr (stream) {
            cb_push_back(1, 1);
            {
                DeviceZoneScopedN("FP_B");
            }
        }
    }
    if constexpr (!stream)
        cb_push_back(1, N);
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
