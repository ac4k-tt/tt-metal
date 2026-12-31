// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace engram {
// A half batch has three 32-lane FP32 vectors, sent together in
// 512 B. Rows 24..31 in each bottom face of an X tile are padding.
constexpr uint32_t gate_slot(uint32_t band) { return 20 + band + (band >= 3 ? 5 : 0); }

// The gate core's CB1 immediately follows its one-page CB9, whose
// base is also present on every root. Only the private X copy changes.
constexpr uint32_t gate_in_x(uint32_t cb9, uint32_t stream, uint32_t half) {
    return cb9 + 4096 + (stream % 2) * 4 * 4096 + gate_slot(3 * half) * 128;
}
}  // namespace engram
