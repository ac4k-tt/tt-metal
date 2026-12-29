// SPDX-License-Identifier: Apache-2.0
#pragma once

// One logical [32,2] BF16 row is one 128-byte interleaved page. A group
// selector is valid only for a live token. R is the static capacity, not T_valid.
namespace rope_pairs {
template <uint32_t R>
constexpr uint32_t cache_row(uint32_t slot, uint32_t offset) {
    return R + R / 6 + slot * 128 + offset;
}

// Ratio-2 consumers use this only after the producing program has finished.
// A discontinuous run within a slot can reference the already committed
// compressed DRAM cache. Sequential Verify blocks read exclusively from L1.
template <uint32_t R, class Current, class Prefix, class Cache>
inline uint64_t group_addr(uint32_t selector, const Current& current, const Prefix& prefix, const Cache& cache) {
    if (selector < R)
        return current.get_noc_addr(selector);
    if (selector < R + R / 6)
        return prefix.get_noc_addr(selector - R);
    return cache.get_noc_addr(selector - R - R / 6);
}
}  // namespace rope_pairs
