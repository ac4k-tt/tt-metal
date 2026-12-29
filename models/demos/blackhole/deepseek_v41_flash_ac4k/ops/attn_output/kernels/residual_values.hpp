// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "control.hpp"

// The two data processors own disjoint column pairs. Widening a BF16
// value into its matching FP32 word is a bit move, not an arithmetic cast.
template <uint32_t Groups, uint32_t Start, uint32_t Count, typename Input, typename Publish>
inline void stage_reduced(
    const Input& y, uint32_t col, uint32_t buf, uint32_t base, Publish publish, uint32_t slot = 4) {
    for (uint32_t j = 0; j < Count; ++j) {
        noc_async_read_one_packet(y.get_noc_addr(col + Start + j), buf + 2048 * j, 2048);
    }
    noc_async_read_barrier();
    const AoGroups<Groups> live(slot);
    for (uint32_t j = 0; j < Count; ++j) {
        for (uint32_t g = 0; g < Groups; ++g) {
            if (!live.contains(g)) {
                publish();
                continue;
            }
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t src = buf + 2048 * j + (g >> 2) * 1024 + (g & 3) * 128 + h * 512;
                const uint32_t dst = base + ((Start + j) * Groups + g) * 4096 + 2048 + h * 1024;
                const auto* input = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src);
                auto* output = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 32
                for (uint32_t k = 0; k < 32; ++k) {
                    const uint32_t w = input[k];
                    output[2 * k] = w << 16;
                    output[2 * k + 1] = w & 0xffff0000;
                }
            }
            publish();
        }
    }
}
