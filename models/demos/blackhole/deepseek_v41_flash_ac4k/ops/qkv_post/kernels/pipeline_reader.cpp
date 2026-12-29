// SPDX-License-Identifier: Apache-2.0
#include "pipeline_projection.h"

using namespace qkv_post;

inline void read_norm(uint32_t kv, bool header_only = false) {
    constexpr bool compact = get_compile_time_arg_val(1);
    const uint32_t t = qkv_post::job_arg<0>();
    cb_reserve_back(2, 1);
    const auto addr = get_write_ptr(2);
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    const auto ctrl = TensorAccessor(dram, arg(CONTROL), 128);
    noc_async_read_one_packet(ctrl.get_noc_addr(1), addr, 128);
    if (header_only) {
        noc_async_read_barrier();
        cb_push_back(2, 1);
        return;
    }
    constexpr auto input = TensorAccessorArgs<l1.next_compile_time_args_offset()>();
    constexpr bool in_dram = get_compile_time_arg_val(input.next_compile_time_args_offset());
    const auto x = TensorAccessor(input, arg(INPUT), 2048);
    const auto out = TensorAccessor(l1, arg(QR), 2048);
    const uint32_t pages = kv ? 1 : 2;
    cb_reserve_back(3, pages);
    // Read row zero from each of the model's tiled Q/KV scales. Each face
    // starts at a 64-byte-aligned destination before local concatenation.
    const auto gamma = TensorAccessor(dram, arg(kv ? KV_GAMMA : GAMMA), 2048);
    const uint32_t count = kv ? 16 : 40;
    const uint32_t first = get_write_ptr(3);
    const uint32_t second = first + count * 64;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t page = gamma.get_noc_addr(i);
        noc_async_read_one_packet(page, first + i * 64, 32);
        noc_async_read_one_packet(page + 512, second + i * 64, 32);
    }
    auto gather = [&](uint32_t src) {
        const uint32_t data = get_read_ptr(0);
#pragma GCC unroll 4
        for (uint32_t z = 0; z < 20; ++z) {
            const uint32_t j = 20 + z;
            const auto from = x.get_noc_addr(j) + qkv_norm::offset(src);
            noc_async_read_one_packet(from, data + 64 * j, 32);
            noc_async_read_one_packet(from + 512, data + 64 * j + 32, 32);
        }
    };
    // NoC1 gathers 0..19. NoC0 writes 20..39 before releasing CB3.
    if (!kv && !in_dram && !compact)
        gather(t);
    noc_async_read_barrier();
    const uint32_t slot = t / 6, step = t % 6, desc = header[4 + slot];
    const uint32_t src = compact ? (desc >> 8) + step : t;
    header[0] = (header[2] & (1u << slot)) && step < (desc & 255) && src < rows;
    const uint32_t packed = (desc >> 8) + step;
    header[1] = src;
    cb_push_back(2, 1);
    if (!kv && !in_dram && compact && header[0]) {
        gather(src);
        noc_async_read_barrier();
    }
    for (uint32_t i = 0; i < count; ++i) {
        auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first + i * 64 + 32);
        auto* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(second + i * 64);
        for (uint32_t j = 0; j < 8; ++j) to[j] = from[j];
    }
    cb_push_back(3, pages);
    if (kv) {
        const bool active = header[0];
        if (active) {
            const auto pairs = TensorAccessor(l1, arg(ANGLES), 128);
            cb_reserve_back(2, 1);
            noc_async_read_one_packet(pairs.get_noc_addr(packed), get_write_ptr(2) + 896, 128);
            noc_async_read_barrier();
            cb_push_back(2, 1);
            cb_wait_front(4, 2);
        }
        if (active || clear_inactive) {
            const auto output = TensorAccessor(head_pages, arg(HEADS), 2048);
#ifdef QKV_DRAFT_BLOCK
            // A slot owns six tiles along the token axis. The first five are
            // its history. Only the live five block positions touch tile 5.
            constexpr uint32_t users = rows / 6;
            const auto cache = TensorAccessor(dram, arg(DRAFT_CACHE), 2048);
            const uint32_t block = (t % users * 6 + 5) * 16;
            const uint32_t row = t / users * 32;
#endif
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t s = active ? get_read_ptr(4) + i * 64 + (i >= 14 ? 2048 : 0) : MEM_ZEROS_BASE;
#ifdef DRAFT_THREE_QUERIES
                // Keep row zero for the first KV in this page. SDPA consumers skip it.
                if ((t / users) % 3 == 0) {
                    const uint32_t batch = (t / (3 * users)) * users + t % users;
                    const auto dst = output.get_noc_addr(batch * 16 + i);
                    noc_async_write_one_packet(s, dst, 32);
                    noc_async_write_one_packet(s + 32, dst + 512, 32);
                }
#else
                const auto dst = output.get_noc_addr(t * 16 + i);
                noc_async_write_one_packet(s, dst, 32);
                noc_async_write_one_packet(s + 32, dst + 512, 32);
#endif
#ifdef QKV_DRAFT_BLOCK
                if (active && t < 5 * users) {
                    const uint64_t page = cache.get_noc_addr(block + i) + row;
                    noc_async_write_one_packet(s, page, 32);
                    noc_async_write_one_packet(s + 32, page + 512, 32);
                }
#endif
            }
            noc_async_write_barrier();
        }
        {
            DeviceZoneScopedN("POST_KV");
        }
    }
    if (!kv && !in_dram) {
        const bool active = header[0];
        if (active)
            cb_wait_front(4, 2);
        if (active || clear_inactive) {
            const uint32_t src = active ? get_read_ptr(4) : MEM_ZEROS_BASE;
#pragma GCC unroll 4
            for (uint32_t j = 20; j < 40; ++j) {
                const auto to = out.get_noc_addr(j) + qkv_norm::offset(t);
                const uint32_t p = src + (active ? j * 64 : 0);
                noc_async_write_one_packet(p, to, 32);
                noc_async_write_one_packet(p + 32, to + 512, 32);
            }
            noc_async_write_barrier();
        }
        cb_reserve_back(2, 1);
        cb_push_back(2, 1);
    }
}

void kernel_main() {
    const uint32_t role = qkv_post::job_arg<1>();
    if (!role)
        stream_weights();
    if (!role)
        return;
    if (role >= 2) {
        read_norm(role & 1);
    }
}
