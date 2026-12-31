// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

using Byte = volatile tt_l1_ptr uint8_t*;
using Word = volatile tt_l1_ptr uint32_t*;
// Map one 32×1024 strip without changing a single BFP8 exponent or magnitude.
template <bool inverse>
void transpose_bytes(uint32_t tiled, uint32_t packed) {
    for (uint32_t t = 0; t < 32; t++) {
        const uint32_t input = tiled + t * 1088;
        for (uint32_t r = 0; r < 32; r++) {
            const uint32_t target = packed + r * 1088;
            const uint32_t e = (r / 16) * 32 + r % 16;
            const uint32_t a = (r / 16) * 512 + (r % 16) * 16;
            auto* te = reinterpret_cast<Byte>(input + e);
            auto* re = reinterpret_cast<Byte>(target + 2 * t);
            if constexpr (inverse) {
                te[0] = re[0];
                te[16] = re[1];
            } else {
                re[0] = te[0];
                re[1] = te[16];
            }
            auto* tm = reinterpret_cast<Word>(input + 64 + a);
            auto* rm = reinterpret_cast<Word>(target + 64 + t * 32);
#pragma GCC unroll 4
            for (uint32_t x = 0; x < 4; x++) {
                if constexpr (inverse) {
                    tm[x] = rm[x];
                    tm[64 + x] = rm[4 + x];
                } else {
                    rm[x] = tm[x];
                    rm[4 + x] = tm[64 + x];
                }
            }
        }
    }
}
