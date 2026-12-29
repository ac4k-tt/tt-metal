// SPDX-License-Identifier: Apache-2.0
#include "group.h"

void kernel_main() {
    constexpr auto ca = TensorAccessorArgs<5>();
    constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    const auto c = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 4096);
    const auto post = TensorAccessor(pa, get_common_arg_val<uint32_t>(1), 4096);
    const auto ctrl = TensorAccessor(ha, get_common_arg_val<uint32_t>(2), 128);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(3), 4096);
    constexpr uint32_t policy = get_compile_time_arg_val(3);
    constexpr bool dense = policy == 8 || policy == 12 || policy >= 15;
    constexpr bool share = policy >= 13;
    constexpr bool share_header = policy == 14 || policy == 16;
    const uint32_t t0 = get_arg_val<uint32_t>(0), col = get_arg_val<uint32_t>(1), rot = get_arg_val<uint32_t>(2);
    Noc noc;
    experimental::CB a(0), scratch(4);
    scratch.reserve_back(1);
    a.reserve_back(1);
    const uint32_t tmp = scratch.get_write_ptr();
    {
        DeviceZoneScopedN("FP_COEFF");
        const bool leader = !share || get_arg_val<uint32_t>(3) == 0;
        if (!share_header || leader) {
            noc_async_read_set_trid(1);
            noc_async_read_one_packet(ctrl.get_noc_addr(1), tmp + 2048, 32);
            noc_async_read_set_trid(0);
        }
        if (leader) {
            for (uint32_t tl = 0; tl < 4; ++tl) {
                noc_async_read_one_packet(c.get_noc_addr(t0 + tl), tmp + tl * 512, 256);
                noc_async_read_one_packet(post.get_noc_addr(t0 + tl), tmp + tl * 512 + 256, 256);
            }
        } else {
            // CB4 has been reserved. Tell the leader this scratch address is safe to fill.
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_semaphore(0)), 1);
        }
        zero_state(a.get_write_ptr());
        clear_half(a.get_write_ptr());
        clear_half(a.get_write_ptr() + 2048);
        if (!share_header || leader) {
            noc_async_read_barrier_with_trid(1);
            scratch.push_back(1);
        }
        noc.async_read_barrier();
        if constexpr (share) {
            if (leader) {
                noc_semaphore_wait(reinterpret_cast<Words>(get_semaphore(0)), 3);
                const uint32_t x = get_arg_val<uint32_t>(4);
                for (uint32_t k = 1; k <= 3; ++k) {
                    noc_async_write(
                        tmp, get_noc_addr(x, get_arg_val<uint32_t>(5 + k), tmp), share_header ? 2080 : 2048);
                }
                noc_async_write_barrier();
                for (uint32_t k = 1; k <= 3; ++k) {
                    noc_semaphore_inc(get_noc_addr(x, get_arg_val<uint32_t>(5 + k), get_semaphore(1)), 1);
                }
            } else {
                noc_semaphore_wait(reinterpret_cast<Words>(get_semaphore(1)), 1);
                if constexpr (share_header)
                    scratch.push_back(1);
            }
            noc_async_atomic_barrier();
        }
        noc_async_write_barrier();
    }
    if constexpr (read_only)
        return;
    const uint32_t live = valid_mask(tmp + 2048, t0);
    auto dst = reinterpret_cast<Words>(a.get_write_ptr());
    for (uint32_t tl = 0; tl < 4; ++tl) {
        if (!(live & (1 << tl)))
            continue;
        auto src = reinterpret_cast<Words>(tmp + tl * 512);
        // Select rows in stream-major order so the next layer can read them directly.
#pragma GCC unroll 4
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t row = (dense ? tl * 4 + s : s * 4 + tl) * 16;
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) dst[row + tl * 4 + i] = src[i * 16 + s];
            dst[256 + row + tl] = src[64 + s * 16];
        }
    }
    a.push_back(1);
    {
        DeviceZoneScopedN("FP_A");
    }
    if constexpr (get_compile_time_arg_val(2) == 2)
        return;
    const uint32_t offset = t0 / 16 * 2048 + t0 % 16 * 64;
    if constexpr (!stream)
        cb_wait_front(2, N);
    for (uint32_t j = 0; j < N; ++j) {
        if constexpr (stream)
            cb_wait_front(2, j + 1);
        DeviceZoneScopedN("FP_STORE");
        const uint32_t src = get_read_ptr(2) + 4096 * j;
        const uint64_t page = out.get_noc_addr(col + ((j + rot) % N) * 8) + offset;
        constexpr uint32_t shift = policy == 3 ? 2 : policy == 4 ? 0 : policy == 5 ? 3 : 1;
        if constexpr (dense) {
            // Only for the experimental [1,1,4R,D] consumer layout.
            const auto dest = out.get_noc_addr(t0 / 8 * 160 + col + ((j + rot) % N) * 8) + (t0 % 8) * 512;
            noc_async_write_one_packet_set_state(dest, 1024, noc_index, (col + 1) % 4);
            noc_async_write_one_packet_with_state(src, uint32_t(dest));
            noc_async_write_one_packet_with_state(src + 1024, uint32_t(dest) + 1024);
            continue;
        }
        if constexpr (policy == 6) {
            for (uint32_t s = 0; s < 4; ++s) {
                const auto dest = out.get_noc_addr(col + ((j + rot) % N) * 8 + s * 160) + offset;
                noc_async_write_one_packet(src + s * 256, dest, 256);
                noc_async_write_one_packet(src + s * 256 + 1024, dest + 1024, 256);
            }
            continue;
        }
        if constexpr (use_vc)
            noc_async_write_one_packet_set_state(page, 256, noc_index, (col + shift) % 4);
        else
            noc_async_write_one_packet_set_state(page, 256);
#pragma GCC unroll 4
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t dest = uint32_t(page) + s * (160 / NUM_DRAM_BANKS) * 4096;
            noc_async_write_one_packet_with_state(src + s * 256, dest);
            noc_async_write_one_packet_with_state(src + s * 256 + 1024, dest + 1024);
        }
    }
    {
        DeviceZoneScopedN("FP_DRAIN");
        noc_async_write_barrier();
    }
}
