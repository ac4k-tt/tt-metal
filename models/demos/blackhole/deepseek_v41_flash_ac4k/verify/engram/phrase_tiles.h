// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace engram {
// Only the reader and three compute threads on a phrase producer see
// this bit. The wire token, projection control and Fabric layout stay
// unchanged. Validate the length of every slot, including the last.
constexpr uint32_t full_phrase_page = 1u << 8;

template <uint32_t Slots, uint32_t Count, typename Header>
inline bool all_slots_have(Header h) {
    constexpr uint32_t all = (1u << Slots) - 1;
    static_assert(Slots == 2 || Slots == 4);
    static_assert(Count == 4 || Count == 6);
    if ((h[2] & all) != all)
        return false;
    for (uint32_t u = 0; u < Slots; ++u)
        if ((h[4 + u] & 255u) != Count)
            return false;
    return true;
}

// A group of four words spans positions (r, r+4, r+8) of two six-row
// slots. The middle field crosses the slot boundary at r=2.
constexpr uint32_t phrase_mask(uint32_t a, uint32_t b, uint32_t r) {
    const bool middle = r < 2 ? a > r + 4 : b > r - 2;
    return (1u << 30) | (a > r ? 511u : 0u) | (middle ? 511u << 9 : 0u) | (b > r + 2 ? 511u << 18 : 0u);
}

// A wire word contains rows r, r+4, r+8. Two registers hold a
// four-row segment of one face. An SFPU register covers 32 floats.
// With twelve slots only the top two faces of each of four E tiles
// are live. Pack them as two full tiles before the NoC handoff, then
// address that same byte sequence as four 16x32 tiles on the reader.
template <bool Short>
struct PhraseTiles {
    static constexpr uint32_t height = Short ? 16 : 32;
    static constexpr uint32_t tile = height * 32 * 2;
    static constexpr uint32_t pages = Short ? 2 : 4;
    static constexpr uint32_t bytes = 4 * tile;
    static_assert(bytes == pages * 2048);

    static constexpr uint32_t base(uint32_t i) { return (i / 4) * height + ((i / 2) % 2) * 8 + i % 2; }
};

#ifdef ENGRAM_TILE16
using ProjectionE = PhraseTiles<true>;
#else
using ProjectionE = PhraseTiles<false>;
#endif
}  // namespace engram
