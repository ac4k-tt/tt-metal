// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

constexpr uint32_t N = get_compile_time_arg_val(0);
constexpr bool stream = get_compile_time_arg_val(1);
constexpr bool read_only = get_compile_time_arg_val(2) == 1;
using Words = volatile tt_l1_ptr uint32_t*;

inline uint32_t valid_mask(uint32_t header, uint32_t t0) {
    auto h = reinterpret_cast<Words>(header);
    uint32_t mask = 0;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t t = t0 + i, u = t / 6;
        const uint32_t count = h[4 + u] & 255;
        if ((h[2] & (1 << u)) && (count == 4 || count == 6) && t % 6 < count)
            mask |= 1 << i;
    }
    return mask;
}

constexpr bool use_vc = get_compile_time_arg_val(3);
inline void zero_state(uint32_t base) { noc_async_write_one_packet_set_state(get_noc_addr(base, noc_index), 512); }
inline void clear_half(uint32_t base) {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) noc_async_write_one_packet_with_state(MEM_ZEROS_BASE, base + i * 512);
}
