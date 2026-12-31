// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

template <uint32_t Capacity, typename Header>
inline uint32_t physical_rows(Header header) {
    static_assert(Capacity == 12 || Capacity == 24);
    uint32_t rows = 0;
    for (uint32_t u = 0; u < Capacity / 6; ++u) {
        const uint32_t count = header[4 + u] & 255;
        if ((header[2] & (1u << u)) && (count == 4 || count == 6)) {
            rows |= ((1u << count) - 1) << (6 * u);
        }
    }
    return rows;
}

// The control decoder has already zeroed inactive slots. Four rows
// per slot fit unconditionally. A slot using its fifth or sixth row
// needs a different map and at most one other active slot.
constexpr bool four_row_slots(uint32_t live) {
    constexpr uint32_t mask = 15u | (15u << 6) | (15u << 12) | (15u << 18);
    return !(live & ~mask);
}

constexpr bool compact_rows(uint32_t live) {
    constexpr uint32_t first = 1u | (1u << 6) | (1u << 12) | (1u << 18);
    const uint32_t slots = live & first;
    const uint32_t rest = slots & (slots - 1);
    return live && (four_row_slots(live) || !(rest & (rest - 1)));
}

// Each strip stays within a single 16x16 face. For sparse K5 in one
// half, take the surrounding 16 rows. With one user in each half,
// choose the 8-row window covering that user's 6 physical positions.
// Extra rows already contain zeros. This map is its own gather/scatter
// descriptor, so the downstream tensor always has six rows per slot.
struct CompactStrips {
    static constexpr uint32_t bytes = 128;
    uint32_t first, second, third, fourth;

    template <typename Copy>
    inline void for_each(Copy copy) const {
        auto strip = [&](uint32_t physical, uint32_t out) {
            copy(physical, out * bytes);
            copy(physical + 512, 512 + out * bytes);
        };
        strip(first, 0);
        strip(second, 1);
        strip(third, 2);
        strip(fourth, 3);
    }
};

struct CompactWindows {
    uint32_t first, second;
};

// Row origins of the two eight-row windows for a compact K5 group.
constexpr CompactWindows compact_windows(uint32_t live) {
    const bool low = live & 0xfff, high = live >> 12;
    const uint32_t a = !low ? 8 : !high || (live & 1) ? 0 : 4;
    const uint32_t b = !high ? 8 : low && (live & (1 << 12)) ? 12 : 16;
    return {a, b};
}

// Resolve physical offsets once. Both slot layouts issue the same eight
// packets, so the two NoCs need only one copy of the issue sequence each.
constexpr CompactStrips compact_strips(uint32_t live) {
    auto offset = [](uint32_t row) { return (row / 16) * 1024 + (row % 16) * 32; };
    if (four_row_slots(live)) {
        return {offset(0), offset(6), offset(12), offset(18)};
    }
    const auto [a, b] = compact_windows(live);
    return {offset(a), offset(a + 4), offset(b), offset(b + 4)};
}

// Physical output rows 0..15 come from the first part of each DST face.
// For the remaining rows, lower is the first source row in that same
// face. K5 uses one bit per physical 4-row group. Top-only layouts do
// not read the bottom at all and keep a valid source address there.
struct CompactOutput {
    bool k3;
    uint32_t mask;
    uint32_t lower;
};

constexpr CompactOutput compact_output(uint32_t live) {
    if (four_row_slots(live)) {
        return {true, 0, 12};
    }
    const auto [a, b] = compact_windows(live);
    const uint32_t groups = (3u << (a / 4)) | (3u << (b / 4));
    // The second eight-row window begins at 8, 12 or 16. For the
    // bottom faces restart in DST at row 0 (unused), 12 or 8.
    return {false, groups, (24 - b) % 16};
}

// The coefficient grid uses consecutive groups of four physical rows.
// A group may straddle a six-row slot boundary.
constexpr bool post_active(uint32_t mask, uint32_t group) { return (mask >> (4 * group)) & 15u; }
constexpr uint32_t post_active_groups(uint32_t mask, uint32_t groups) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < groups; ++i) {
        n += post_active(mask, i);
    }
    return n;
}
