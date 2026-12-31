// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace indexer {
constexpr uint32_t qk_depth = 2;
static_assert(1 <= qk_depth && qk_depth <= 4);

// The producer and receiver count all physical slots, including lanes
// with no work. The receiver alone advances the CB14 read pointer.
template <uint32_t sources>
constexpr uint32_t qk_offset(uint32_t round, uint32_t lane) {
    return ((round % qk_depth) * sources + lane) * 24 * 2048;
}
}  // namespace indexer
