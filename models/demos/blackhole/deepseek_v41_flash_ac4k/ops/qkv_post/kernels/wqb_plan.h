// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace qkv_post::wqb {
// Per reader in the 4 KiB scale shard. Even the largest (24-row) row
// table ends before the two address tables. The job word stays at 4092.
constexpr uint32_t layers = 40;
constexpr uint32_t plan_offset = 3328;
constexpr uint32_t plan_stride = layers * sizeof(uint64_t);
constexpr uint32_t strip = 80 * 1088;
constexpr uint32_t packet = 16384;
constexpr uint32_t head = strip % packet;
static_assert(3072 + 24 * 4 <= plan_offset && plan_offset + 2 * plan_stride <= 4092);
static_assert(head == 5120 && strip == head + 5 * packet);
}  // namespace qkv_post::wqb
