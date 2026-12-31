// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// A worker receives four contiguous FP32 gates or the first 64 bytes
// of a tile for every physical row. Every worker uses the same stride.
constexpr uint32_t gate_stride = 16;

// Each FP32 tile has four 16x16 faces in TL, TR, BL, BR order.
// On a persistent template the old diagonal must be cleared even if
// this slot just became inactive. Never load an invalid gate.
template <
    uint32_t rows,
    uint32_t first,
    uint32_t count,
    bool persistent,
    uint32_t stride = gate_stride,
    class Tile,
    class Input>
inline void scatter_diagonal(Tile dst, Input src, uint32_t live) {
    static_assert(rows == 12 || rows == 24);
    static_assert(stride == 4 || stride == 16);
    static_assert((first == 0 && (count == 2 || count == 4)) || (first == 2 && count == 2));
    // The B16 reader and writer share their code budget with both
    // projections. Use the same loop in traced and uninstrumented runs.
#pragma GCC unroll 24
    for (uint32_t t = 0; t < rows; ++t) {
        const bool active = (live & (1u << t)) != 0;
        if (!persistent && !active) {
            continue;
        }
        const uint32_t diagonal = (t / 16) * 768 + (t % 16) * 17;
#pragma GCC unroll 4
        for (uint32_t s = first; s < first + count; ++s) {
            dst[s * 1024 + diagonal] = active ? src[t * stride + s] : 0;
        }
    }
}
