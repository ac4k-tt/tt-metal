// SPDX-License-Identifier: Apache-2.0
#pragma once

// One WoA producer packs two adjacent 8x32 BF16 tiles per row band.
// CB3 and CB12 have room for all 16 producers, in either order.
template <uint32_t mt>
struct GatherLayout {
    static_assert(mt == 2 || mt == 3);
    static constexpr uint32_t width = 1;
    static constexpr uint32_t passes = mt / width;
    static constexpr uint32_t bytes = width * 1024;
    static constexpr uint32_t pages = width * 32;

    static constexpr uint32_t offset(uint32_t pass, uint32_t column) { return (pass * 16 + column) * bytes; }
    // Translate the original band-major input index. All WoB K blocks
    // begin on pair boundaries and have even lengths, including K=2.
    static constexpr uint32_t tile(uint32_t index) {
        if constexpr (width == 1)
            return index;
        return (index & 30u) * mt + 2 * (index / 32) + (index & 1);
    }
};
