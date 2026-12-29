// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace qkv_norm {
// Each 32-column tile consists of four 16x16 faces. Gather a row
// into consecutive 32-byte packets, preserving the order for scatter.
inline uint32_t offset(uint32_t row) { return (row / 16) * 1024 + (row % 16) * 32; }

template <bool DRAM, class Tensor>
inline void gather(const Tensor& tensor, uint32_t row, uint32_t kv, uint32_t split = 40) {
    constexpr uint32_t cb = 0;
    const uint32_t count = kv ? 16 : 40;
    const uint32_t pages = kv ? 1 : 2;
    cb_reserve_back(cb, pages);
    const uint32_t base = get_write_ptr(cb);
    // GDDR reads preserve the low six address bits, L1 only the low
    // four. Use scratch with the matching row parity for DRAM sources.
    constexpr uint32_t scratch = 7;
    uint32_t staging = 0;
    if constexpr (DRAM) {
        cb_reserve_back(scratch, 3);
        staging = get_write_ptr(scratch) + (row % 2) * 32;
    }
    // The other data mover gathers the upper half of a Q row from L1.
    constexpr uint32_t first = 0;
    const uint32_t work = !kv && !DRAM ? 20u : count;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < work; ++i) {
        const uint32_t j = i + first < count ? i + first : i + first - count;
        const uint64_t src = tensor.get_noc_addr(kv * split + j) + offset(row);
        const uint32_t target = DRAM ? staging + j * 128 : base + j * 64;
        noc_async_read_one_packet(src, target, 32);
        noc_async_read_one_packet(src + 512, target + (DRAM ? 64 : 32), 32);
    }
    noc_async_read_barrier();
    if constexpr (DRAM) {
        const auto dst = get_noc_addr(my_x[noc_index], my_y[noc_index], base);
        for (uint32_t i = 0; i < count * 2; ++i) {
            noc_async_write_one_packet(staging + i * 64, dst + i * 32, 32);
        }
        noc_async_write_barrier();
    }
    cb_push_back(cb, pages);
}
}  // namespace qkv_norm
