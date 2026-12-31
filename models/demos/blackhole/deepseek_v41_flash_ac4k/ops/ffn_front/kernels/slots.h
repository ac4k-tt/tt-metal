// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Bits 4 and 5 of each six-row slot distinguish K=5 from K=3. The
// two-slot instance always has zeroes in the upper twelve positions.
// For four-row slots only, two slots occupy one eight-token page in L1.
// Physical DRAM row numbers are always 6*u+j, including empty slots.
inline bool four_rows(uint32_t valid) {
    constexpr uint32_t tail = 0x30;
    return (valid & (tail | (tail << 6) | (tail << 12) | (tail << 18))) == 0;
}
