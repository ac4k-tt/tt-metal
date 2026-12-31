// SPDX-License-Identifier: Apache-2.0
#pragma once

// The layout is selected with the weight binding. Preserve the original
// route order and the exact bits of each score. A native invalid ID is
// 0xffff in the low half, even when its high half is zero.
namespace ep32 {
constexpr uint32_t experts = EP32_EXPERTS;
static_assert(experts == 12 || experts == 13);

inline uint32_t slot(volatile tt_l1_ptr uint32_t* record, uint32_t choice) {
    const uint32_t word = record[choice];
    if constexpr (experts == 12) {
        record[6 + choice] = word & 0xffff0000u;
        return word & 0xffffu;
    }
    return word >> 16;
}
}  // namespace ep32
