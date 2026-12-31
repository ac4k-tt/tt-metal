// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// One row per worker. Same BF16 table and zero semantics as draft_state.cpp.
// History never builds speculative indices. Proposals read the original U
// frontiers and bonus IDs directly, without a 5U-row concat for either input.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

namespace {
inline uint32_t canonical(uint32_t pair) {
    const uint32_t lo = (pair & 0x7fffu) ? pair & 0xffffu : 0;
    const uint32_t hi = (pair & 0x7fff0000u) ? pair & 0xffff0000u : 0;
    return hi | lo;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    constexpr uint32_t page = get_compile_time_arg_val(1);
    constexpr uint32_t heads = get_compile_time_arg_val(2);
    constexpr uint32_t width = get_compile_time_arg_val(3);
    constexpr uint32_t noise = get_compile_time_arg_val(4);
    constexpr auto pos_args = TensorAccessorArgs<5>();
    constexpr auto tab_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile = 2048;
    const auto row = get_arg_val<uint32_t>(0);
#ifdef PROPOSAL
    constexpr auto mask_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto tok_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
    constexpr uint32_t count = 3, slots = 8 + width / 32;
    const auto user = row % users;
#else
    constexpr uint32_t count = 2, slots = 6;
    const auto user = row;
#endif
    constexpr uint32_t pos = slots * tile, cos = pos + (page + 63) / 64 * 64, sin = cos + 128;
    constexpr uint32_t mask = sin + 128, bonus = mask + width * 2;
    static_assert(width % 32 == 0 && heads <= 16 && page % 4 == 0);
    Noc noc;
    experimental::CB cb(0);
    cb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
    const auto p = TensorAccessor(pos_args, get_common_arg_val<uint32_t>(0), page);
    noc.async_read(p, cb, page, {.page_id = user / (page / 4)}, {.offset_bytes = pos});
#ifdef PROPOSAL
    if (row < users) {
        const auto src = TensorAccessor(tok_args, get_common_arg_val<uint32_t>(6), 4);
        noc.async_read(src, cb, 4, {.page_id = user}, {.offset_bytes = bonus});
    }
#endif
    noc.async_write_zeros(cb, slots * tile, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
    const auto frontier = w[pos / 4 + user % (page / 4)];
#ifdef PROPOSAL
    const uint32_t position = frontier + row / users + 1;
    const auto table = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(5), width * 2);
    noc.async_read(table, cb, width * 2, {.page_id = frontier}, {.offset_bytes = mask});
    if (row >= users) {
        w[bonus / 4] = noise;
    }
    const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(9), 4);
    noc.async_write(cb, ids, 4, {.offset_bytes = bonus}, {.page_id = row});
#else
    const uint32_t position = frontier;
#endif
    const auto c = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(1), 128);
    const auto s = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(2), 128);
    noc.async_read(c, cb, 128, {.page_id = position}, {.offset_bytes = cos});
    noc.async_read(s, cb, 128, {.page_id = position}, {.offset_bytes = sin});
    for (uint32_t i = 0; i < 8; ++i) {
        w[i] = 0x3f803f80u;
        w[128 + i] = 0x3f803f80u;
    }
    noc.async_read_barrier();
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t dst = i / 16 * 512 + i % 16 / 8 * 128 + i % 8;
        w[2 * 512 + dst] = canonical(w[cos / 4 + i]);
        w[4 * 512 + dst] = canonical(w[sin / 4 + i]);
#ifdef PROPOSAL
        w[6 * 512 + dst] = canonical(w[sin / 4 + i] ^ 0x80008000u);
#endif
    }
    for (uint32_t field = 0; field < count; ++field) {
        const auto output = TensorAccessor(out_args, get_common_arg_val<uint32_t>(field < 2 ? 3 + field : 7), tile);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t src = j < 14 ? (field != 0) : 2 + field * 2 + j - 14;
            noc.async_write(cb, output, tile, {.offset_bytes = src * tile}, {.page_id = 16 * row + j});
        }
    }
#ifdef PROPOSAL
    const auto output = TensorAccessor(out_args, get_common_arg_val<uint32_t>(8), tile);
    for (uint32_t j = 0; j < width / 32; ++j) {
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t i = 0; i < 16; ++i) {
                w[(8 + j) * 512 + i / 8 * 128 + h * 8 + i % 8] = canonical(w[mask / 4 + j * 16 + i]);
            }
        }
        noc.async_write(cb, output, tile, {.offset_bytes = (8 + j) * tile}, {.page_id = row * (width / 32) + j});
    }
#endif
    noc.async_write_barrier();
}
