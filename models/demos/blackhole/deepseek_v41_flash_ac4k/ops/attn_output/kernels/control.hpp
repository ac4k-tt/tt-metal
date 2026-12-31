// SPDX-License-Identifier: Apache-2.0
#pragma once

// Consume the same slot limits as the Attention writer, including short offers.
// All paths use six physical rows per user, including on K=3 rounds.
template <typename Header>
inline bool ao_active(Header header, uint32_t t) {
    const uint32_t slot = t / 6;
    return header[slot] && t % 6 < header[4 + slot];
}

// A single active slot fits in one 8-row tile. With no live slots it is
// safe to project the first slot, whose inputs are zero. Slots denotes
// the regular path for more than one active user.
template <uint32_t Slots, typename Header>
inline uint32_t ao_single_slot(Header header) {
    static_assert(Slots == 1 || Slots == 2 || Slots == 4);
    uint32_t chosen = Slots;
    for (uint32_t u = 0; u < Slots; ++u) {
        if (header[u] && header[4 + u]) {
            if (chosen != Slots) {
                return Slots;
            }
            chosen = u;
        }
    }
    return chosen == Slots ? 0 : chosen;
}

// mHC uses one four-position group per FP32 tile. A single six-row
// slot touches exactly two adjacent groups, irrespective of its offset.
template <uint32_t Groups>
struct AoGroups {
    static_assert(Groups == 3 || Groups == 6);
    uint32_t first, count;
    explicit AoGroups(uint32_t slot) {
        const bool single = slot < 2 * Groups / 3;
        first = single ? slot * 6 / 4 : 0;
        count = single ? 2 : Groups;
    }
    bool contains(uint32_t g) const { return g >= first && g < first + count; }
};
