// SPDX-License-Identifier: Apache-2.0
// Reuse each BF16 tile as soon as PACK publishes it. The write command
// buffer sends full tiles to DRAM while the packer prepares row-major data.
#include "readout_exchange.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t x0 = get_compile_time_arg_val(1);
    constexpr uint32_t y0 = get_compile_time_arg_val(2);
    constexpr bool split = get_compile_time_arg_val(3);
    constexpr uint32_t rows = get_compile_time_arg_val(4);
    constexpr auto ta = TensorAccessorArgs<5>();
    constexpr auto ra = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    const auto tiled = TensorAccessor(ta, get_common_arg_val<uint32_t>(0), 2048);
    const auto rm = TensorAccessor(ra, get_common_arg_val<uint32_t>(1), 10240);
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t first = rank * 5;
    DeviceZoneScopedN("CW_ALL");
    constexpr auto wa = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(wa, get_common_arg_val<uint32_t>(2), 4096);
    constexpr auto cbw = 7;
    cb_reserve_back(cbw, 5);
    const uint32_t base = get_write_ptr(cbw);
    for (uint32_t g = 0; g < 5; ++g) {
        const auto src = w.get_noc_addr(first + g);
        noc_async_read_one_packet(src, base + g * 4096, 64);
        noc_async_read_one_packet(src + 1024, base + g * 4096 + 1024, 64);
    }
    cb_reserve_back(2, 1);
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 1024; ++i) {
        ones[i] = 0x3f800000u;
    }
    cb_push_back(2, 1);
    noc_async_read_barrier();
    cb_push_back(cbw, 5);
    static_assert(T == 12 || T == 24);
    if constexpr (split) {
        // Use the otherwise idle output NoC until scaled tiles are ready.
        cb_wait_front(12, 1);
        const uint32_t row = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(12));
        cb_pop_front(12, 1);
        share_rows<T, true>(rank, x0, y0, row);
        noc_async_atomic_barrier();
    }

    cb_wait_front(10, 1);
    {
        DeviceZoneScopedN("CW_gotout");
    }
    const uint32_t src = get_read_ptr(10);
    for (uint32_t g = 0; g < 5; ++g) {
        if (g) {
            cb_wait_front(10, g + 1);
        }
        noc_async_write(src + g * 2048, tiled.get_noc_addr(first + g), 2048);
    }
    cb_wait_front(11, 5);
    const uint32_t dst = get_read_ptr(11);
    // Both sources stay live until the final ACK. Stagger the first
    // bank across the writers instead of serializing all rows on bank 0.
#pragma GCC unroll 24
    for (uint32_t t = 0; t < rows; ++t) {
        const uint32_t row_id = (t + rank % rows) % rows;
        noc_async_write(dst + row_id * 320, rm.get_noc_addr(row_id) + first * 64, 320);
    }
    noc_async_write_barrier();
    cb_pop_front(11, 5);
    cb_pop_front(10, 5);
}
