// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace route_bias {
// A full FP32 tile has four 16x16 faces. Each Blackhole SFPU vector addresses
// 32 values. Moving by two faces on the same tile preserves both row and column.
constexpr uint32_t lower_faces_bytes = 2 * 16 * 16 * sizeof(uint32_t);
constexpr uint32_t lower_faces_vectors = lower_faces_bytes / (32 * sizeof(uint32_t));
}  // namespace route_bias
