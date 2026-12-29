// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
// Keep all complete sweeps. Redistribute the final incomplete sweep
// across as many lanes as possible without crossing a 16-tile score
// page or an 8-tile mask word group. The packet layout for a full
// four-tile group, including the paired prefix, never changes.
struct KeyTail {
    uint32_t groups, column, width;

    // A sweep can start in the middle of a mask line. Use 3+1 there,
    // then 3+3+2 in each full line. Both patterns preserve row order.
    static constexpr uint32_t triple_offset(uint32_t lane, bool half) {
        if (half && lane >= 2)
            return 4 + (lane - 2) * 3 - (lane - 2) / 3;
        return 3 * lane - lane / 3;
    }

    static constexpr uint32_t step_for(uint32_t tiles, uint32_t workers, bool half) {
        if (tiles <= workers)
            return 1;
        if (tiles <= 2 * workers)
            return 2;
        return tiles <= triple_offset(workers, half) ? 3 : 4;
    }

    static constexpr uint32_t active(uint32_t tiles, uint32_t workers) {
        if (tiles >= 4 * workers)
            return workers;
        const uint32_t step = step_for(tiles, workers, false);
        if (step == 3)
            return (tiles / 8) * 3 + (tiles % 8 + 2) / 3;
        return (tiles + step - 1) / step;
    }

    static constexpr KeyTail assign(uint32_t tiles, uint32_t lane, uint32_t workers) {
        const uint32_t full = tiles / (4 * workers);
        const uint32_t rest = tiles - full * (4 * workers);
        const bool half = (tiles - rest) & 4;
        const uint32_t step = step_for(rest, workers, half);
        const uint32_t offset = step == 3 ? triple_offset(lane, half) : lane * step;
        if (offset >= rest)
            return {full, 0, 4};
        const uint32_t end = step == 3 ? triple_offset(lane + 1, half) : offset + step;
        return {full + 1, tiles - rest + offset, (end < rest ? end : rest) - offset};
    }

    constexpr uint32_t columns(uint32_t i) const { return i + 1 == groups ? width : 4; }
    constexpr uint32_t start(uint32_t i, uint32_t normal) const { return columns(i) < 4 ? column : normal; }
};

// Repartition only complete sweeps of a slot. Keep the original order
// for incomplete sweeps, including a partial group at the end of a lane.
template <bool four, bool pair_first = false, bool single_first = false>
struct KeyPlan {
    static_assert(!single_first || !four || pair_first);
    static_assert(!pair_first || four);
    uint32_t pairs;

    static constexpr KeyPlan for_slot(uint32_t tiles, uint32_t workers) { return {tiles / (8 * workers)}; }
    // Split only the first complete quad into two paired sweeps.
    // Each worker covers 8 columns per sweep. After both sweeps
    // the address and CB cursor coincide with the quad-only plan.
    constexpr uint32_t leading_pairs() const { return pair_first && pairs >= 2 ? 2 : 0; }
    constexpr uint32_t quads() const { return four ? (pairs - leading_pairs()) / 2 : 0; }
    // A leading pair may itself be two single sweeps. The physical
    // addresses coincide again at group two, even for odd worker counts.
    constexpr uint32_t split_pair() const { return single_first && pairs != 0; }
    constexpr uint32_t transactions(uint32_t groups) const { return groups - pairs - quads() + split_pair(); }

    // A four-group packet contains eight physical tiles from one bank.
    // Up to one leftover pair of sweeps follows the four-group prefix.
    constexpr uint32_t first(uint32_t tx) const {
        if (split_pair()) {
            if (tx < 2)
                return tx;
            --tx;
        }
        const uint32_t q = quads(), lead = leading_pairs();
        if (tx < lead)
            return tx * 2;
        if (tx < q + lead)
            return tx * 4 - lead * 2;
        return tx + 3 * q + (tx - q < pairs - 2 * q ? tx - q : pairs - 2 * q);
    }
    constexpr uint32_t span(uint32_t tx) const {
        if (split_pair()) {
            if (tx < 2)
                return 1;
            --tx;
        }
        if (tx < leading_pairs())
            return 2;
        return tx < quads() + leading_pairs() ? 4 : (tx < pairs - quads() ? 2 : 1);
    }
    constexpr bool paired(uint32_t i) const { return (!single_first || i >= 2) && i < pairs * 2; }
    // A pair transposes into contiguous groups in one 48-tile CB4
    // reservation. Two adjacent complete pairs can share one switch to
    // gate reduction, regardless of the NoC packet width.
    template <uint32_t depth>
    constexpr uint32_t math_span(uint32_t i, uint32_t remain) const {
        static_assert(depth == 2 || depth == 4);
        if (paired(i))
            return depth == 4 && paired(i + 2) ? 4 : 2;
        return i == 0 ? 1 : (remain < depth ? remain : depth);
    }
    // Fill both halves of the first head wave even when the last
    // transaction covers a single group or only a few columns.
    template <uint32_t depth>
    constexpr uint32_t head_span(uint32_t i, uint32_t remain) const {
        return i == 0 ? (remain < depth ? remain : depth) : math_span<depth>(i, remain);
    }
    // Widen the QK/gate interval independently of the key reader.
    // UNPACK still holds at most four key groups at a time. Every
    // interior subwindow starts at a multiple of four, including after wrap.
    template <uint32_t depth, bool early>
    static constexpr uint32_t filled_span(uint32_t i, uint32_t remain) {
        static_assert(depth >= 4 && depth <= 16 && depth % 4 == 0);
        const uint32_t budget = early && i == 0 ? 4 : depth;
        return remain < budget ? remain : budget;
    }
    // Split just the first four groups at an output-pair boundary.
    // On the second window CB4 starts two groups into its allocation.
    // Never cross the ring end, even when the requested depth exceeds 4.
    template <uint32_t depth>
    static constexpr uint32_t pair_first_span(uint32_t i, uint32_t remain) {
        static_assert((!four || pair_first) && depth >= 4 && depth <= 16 && depth % 4 == 0);
        const uint32_t budget = single_first && i < 2 ? 1 : (i < 4 ? 2 : depth);
        return remain < budget ? remain : budget;
    }
    constexpr uint32_t interleave(uint32_t i) const { return !paired(i) ? 0u : (paired(i + 2) ? 4u : 2u); }
    constexpr bool wide(uint32_t i) const { return four && (!pair_first || i >= 4) && i < (pairs / 2) * 4; }
    constexpr uint32_t output_span(uint32_t i) const { return wide(i) ? 4 : (paired(i) ? 2 : 1); }
    constexpr uint32_t tile(uint32_t i, uint32_t lane, uint32_t workers) const {
        if (wide(i))
            return ((i >> 2) * workers + lane) * 16 + (i & 2) * 4 + (i & 1);
        return paired(i) ? ((i >> 1) * workers + lane) * 8 + (i & 1) : (i * workers + lane) * 4;
    }
    constexpr uint32_t bit(uint32_t i, uint32_t lane, uint32_t workers, uint32_t j) const {
        return paired(i) ? (i & 1) + 2 * j : ((lane + i * workers) & 1) * 4 + (j & 1) * 2 + j / 2;
    }
    // Interleave the even and odd columns as the QK tiles are packed.
    // The gate then consumes complete contiguous groups of four tiles.
    constexpr uint32_t output_tile(uint32_t i, uint32_t lane, uint32_t workers) const {
        return tile(i, lane, workers) + (paired(i) ? 3 * (i & 1) : 0);
    }
    static constexpr uint32_t score_slot(bool pair, uint32_t part, uint32_t row, uint32_t j) {
        return pair ? (j >> 1) * 24 + row * 4 + 2 * (j & 1) + (part & 1) : row * 4 + (j & 1) * 2 + (j >> 1);
    }
    // Split QK publishes two adjacent 8 KiB rows, one at a time per
    // query. The gate receiver sees each as a normal four-tile group.
    static constexpr uint32_t row_slot(bool pair, uint32_t part, uint32_t j) {
        return pair ? 2 * j + part : score_slot(false, 0, 0, j);
    }
    // Two rows are published at a time in the second head wave.
    // CB4 advances after each pair, so the odd half of every tile
    // in that wave is relative to the already advanced pointer.
    static constexpr uint32_t producer_half(uint32_t row, uint32_t rows, uint32_t parts, uint32_t part, uint32_t j) {
        const uint32_t first = row < rows / 2 ? row * parts * 16 : 1;
        return first + 2 * row_slot(parts == 2, part, j);
    }
    // Invert first() for a shared bitmap read. Words for the second
    // pair in a 16-tile burst follow the first eight in the same row.
    static constexpr uint32_t mask_words = four ? 16 : 8;
    constexpr uint32_t mask_offset(uint32_t i) const {
        if (single_first && i < 2)
            return i * (6 * mask_words);
        const uint32_t shift = split_pair();
        if (wide(i))
            return ((i >> 2) + (pair_first ? 1 : 0) + shift) * (6 * mask_words) + (i & 2) * 4;
        if (pair_first && i < 4 && paired(i))
            return ((i >> 1) + shift) * (6 * mask_words);
        const uint32_t tx = paired(i) ? (i >> 1) - quads() : i - pairs - quads();
        return (tx + shift) * (6 * mask_words);
    }
    // Wide packets land in parity, feature, key order. All 64 pages
    // remain allocated until UNPACK finishes the fourth score group.
    constexpr uint32_t operand(uint32_t i, uint32_t d) const {
        return wide(i) ? (i & 1) * 32 + d * 8 + (i & 2) * 2 : d * 4;
    }
};
// One mixed query stacks 16 heads from each of two successive
// positions. The two waves occupy adjacent tiles of each key column.
// Traverse a complete key window for each mixed query before moving on.
struct HeadWindow {
    uint32_t width;            // 1..4 groups
    uint32_t interleaved = 4;  // Number of groups in complete key pairs, capped by width.
    struct Publication {
        uint32_t tiles;     // First complete CB4 group(s), or a prefix of one.
        uint32_t products;  // Number of QK products before publishing those tiles.
    };

    // Position-major CB4 uses 16x32 BF16 half tiles. Within each
    // pair of positions the low and high waves share a 32x32 tile.
    // A complete prefix is always a multiple of eight tiles, so the
    // same mapping holds relative to an advanced CB4 write pointer.
    static constexpr uint32_t half_slot(uint32_t slot) { return (slot & ~7u) * 2 + (slot & 7u); }

    // A three- or four-group burst writes the first two groups into
    // disjoint slots from the last one or two. Release both as soon as
    // their last mixed query has been packed. In a ragged two-group
    // burst the first group can stand alone if it isn't interleaved.
    constexpr Publication publication(uint32_t span, uint32_t rows, uint32_t columns) const {
        if (span != width)
            return {0, 0};
        if (width > 2)
            return {48, (rows - 1) * width + 2};
        if (width == 2 && !interleaved)
            return {24, 2 * rows - 1};
        if (columns == 4 && rows > 2)
            return {(rows - 2) * 4, (rows - 1) * width};
        return {0, 0};
    }
    // At width three i < 18. Multiplication by 11/32 gives the exact
    // quotient here, without a variable divisor on the TRISCs.
    constexpr uint32_t query(uint32_t i) const { return width == 3 ? (i * 11) >> 5 : i >> (width >> 1); }
    constexpr uint32_t part(uint32_t i) const { return width == 3 ? i - 3 * query(i) : i & (width - 1); }
    constexpr uint32_t slot(uint32_t i, uint32_t rows, uint32_t columns, uint32_t j) const {
        const uint32_t row = query(i), wave = row >= rows / 2, pair = row - (wave ? rows / 2 : 0);
        // A paired burst interleaves the even and odd groups. For a
        // short tail preserve the original reader's 0,2,1,3 mapping.
        const uint32_t g = part(i);
        const uint32_t col = width > 1 && g < interleaved ? (g >> 1) * 8 + 2 * j + (g & 1)
                                                          : g * 4 + (columns <= 2 ? j : (j & 1) * 2 + (j >> 1));
        return (col >> 2) * 24 + pair * 8 + (col & 3) * 2 + wave;
    }
};
using KeyPairs = KeyPlan<false>;
}  // namespace indexer
