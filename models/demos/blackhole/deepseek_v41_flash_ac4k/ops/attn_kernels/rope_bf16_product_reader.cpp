// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Read the SDPA result and coefficient tiles without expanding the coefficient rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto cos_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t x_cb = get_compile_time_arg_val(0);
    constexpr uint32_t cos_cb = get_compile_time_arg_val(1);
    constexpr uint32_t swap_cb = get_compile_time_arg_val(2);
    constexpr uint32_t sin_cb = get_compile_time_arg_val(3);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t page = 16 * (core / 2) + 14 + core % 2;

    Noc noc;
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto c = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1), 2048);
    const auto s = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2), 2048);
    experimental::CB x_tile(x_cb), cos_tile(cos_cb), swap_tile(swap_cb), sin_tile(sin_cb);
    x_tile.reserve_back(1);
    cos_tile.reserve_back(1);
    swap_tile.reserve_back(1);
    sin_tile.reserve_back(1);
    noc.async_read(x, x_tile, 2048, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(c, cos_tile, 2048, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(s, sin_tile, 2048, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_write_zeros(swap_tile, 2048, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();

    volatile tt_l1_ptr uint16_t* swap = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(swap_tile.get_write_ptr());
    const auto index = [](uint32_t row, uint32_t col) {
        return (((row / 16) * 2 + col / 16) * 16 + row % 16) * 16 + col % 16;
    };
    for (uint32_t col = 0; col < 32; col += 2) {
        swap[index(col, col + 1)] = 0x3f80;
        swap[index(col + 1, col)] = 0xbf80;
    }
    noc.async_read_barrier();
    cos_tile.push_back(1);
    swap_tile.push_back(1);
    sin_tile.push_back(1);
    x_tile.push_back(1);
}
