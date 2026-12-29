// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

// One lane owns a physical row and, at capacity four, possibly a second.
// The L0 token determines all 24 coefficients. A pair of tokens fits one
// aligned DRAM page. Publish three FP32 tiles directly to the consumers.
template <uint32_t C, uint32_t A>
inline void write_coefficients() {
    constexpr uint32_t rows = get_compile_time_arg_val(C);
    constexpr auto weight_args = TensorAccessorArgs<C + 1>();
    constexpr auto ctrl_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    constexpr auto l1_args = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();
    constexpr auto dram_args = TensorAccessorArgs<l1_args.next_compile_time_args_offset()>();
    const auto weights = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(A), 192);
    const auto ctrl = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(A + 1), 128);
    const auto post = TensorAccessor(l1_args, get_common_arg_val<uint32_t>(A + 2), 4096);
    const auto comb = TensorAccessor(l1_args, get_common_arg_val<uint32_t>(A + 3), 4096);
    const auto pre = TensorAccessor(dram_args, get_common_arg_val<uint32_t>(A + 4), 4096);
    const uint32_t lane = get_arg_val<uint32_t>(0);
    if (lane >= rows)
        return;
    cb_reserve_back(0, 4);
    const uint32_t buf = get_write_ptr(0);
    const uint32_t dst = buf + 4096;
    const auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    auto* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    noc_async_read(ctrl.get_noc_addr(1), buf, 128);
    for (uint32_t i = 0; i < 3 * 4096; i += MEM_ZEROS_SIZE) {
        const uint32_t bytes = 3 * 4096 - i;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + i, bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (uint32_t row = lane; row < rows; row += 16) {
        const uint32_t slot = row / 6;
        if (!(h[2] & (1u << slot)) || row % 6 >= (h[4 + slot] & 255))
            continue;
        const uint32_t token = h[8 + row];
        noc_async_read(weights.get_noc_addr(token / 2), buf + 128, 192);
        noc_async_read_barrier();
        const auto* mix = h + 32 + (token & 1) * 24;
        for (uint32_t i = 0; i < 4; ++i) {
            values[i] = mix[i];
            values[1024 + 16 * i] = mix[4 + i];
            for (uint32_t j = 0; j < 4; ++j) values[2048 + 16 * i + j] = mix[8 + 4 * i + j];
        }
        noc_async_write(dst, pre.get_noc_addr(row), 4096);
        noc_async_write(dst + 4096, post.get_noc_addr(row), 4096);
        noc_async_write(dst + 8192, comb.get_noc_addr(row), 4096);
        noc_async_write_barrier();
    }
}
