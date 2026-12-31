// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefix_merge.h"

namespace indexer::ranked_prefix {
// The first 1024 bytes of each 4096-byte RX slot contain 512 BF16s
// in descending local rank order. Source bits dominate all position
// bits in the global comparator. Permuting a tie within one source
// cannot change how many entries are selected from any source.
template <bool cursor = false, bool seeded = false, class Scores, class Counts>
inline void select(Scores scores, Counts counts) {
    static_assert(!seeded || cursor);
    if constexpr (cursor) {
        // Only endpoints from distinct lists are compared. No low
        // offset bit can change the order across two sources. Within
        // a source we still resolve partial ties by the original tag.
        prefix_merge::select_by<true, seeded>(
            [&](uint32_t offset) {
                const uint32_t score = scores[offset];
                return prefix_merge::order((score << 16) | offset);
            },
            counts);
        return;
    }
    prefix_merge::select_by(
        [&](uint32_t rank, uint32_t j) {
            const uint32_t score = scores[(rank << 11) + j];
            return prefix_merge::order((score << 16) | (rank << 11));
        },
        counts);
}

// [lo,hi) is the complete run with the cutoff bit pattern. Return
// exactly the order statistics [start,stop) in that run. The raw
// LLK tag of j is 1024*(j/256) + 64*(j%16) + (j/16)%16. Negative
// values prefer low tags. Mirroring j about 511 reverses every tag
// bit that varies within the source, so one walk handles both signs.
template <class Emit>
inline void tied(uint32_t lo, uint32_t hi, uint32_t start, uint32_t stop, bool negative, Emit emit) {
    const uint32_t mask = negative ? 0 : 511;
    if ((lo >> 4) == ((hi - 1) >> 4)) {
        for (uint32_t j = start; j < stop; ++j) emit(negative ? lo + j : hi - 1 - j);
        return;
    }
    const uint32_t limit = negative ? hi : 512 - lo;
    uint32_t a = negative ? lo : 512 - hi;
    for (;;) {
        const uint32_t boundary = (a | 255u) + 1;
        const uint32_t b = limit < boundary ? limit : boundary;
        if (start < b - a) {
            for (uint32_t row = 0; row < 16; ++row) {
                const uint32_t first = a + ((row - a) & 15);
                if (first >= b)
                    continue;
                const uint32_t length = (b + 15 - first) >> 4;
                const uint32_t end = stop < length ? stop : length;
                for (uint32_t j = start; j < end; ++j) emit((first + 16 * j) ^ mask);
                if (stop <= length)
                    return;
                start = start > length ? start - length : 0;
                stop -= length;
            }
        } else {
            start -= b - a;
            stop -= b - a;
        }
        if (b == limit)
            return;
        a = b;
    }
}

// Every fully selected tie can be read straight from the ID table.
// At most one source can have a partially selected tie in the entire
// gather. Only readers whose output intersects that tie search its edges.
template <
    uint32_t begin,
    uint32_t end,
    bool keep_positions = true,
    class Counts,
    class Scores,
    class Output,
    class Fetch>
inline void gather(Counts counts, Scores scores, Output positions, Output ids, Fetch fetch) {
    static_assert(begin < end && end <= 512);
    uint32_t base = 0;
    for (uint32_t rank = 0; rank < 8 && base < end; ++rank) {
        const uint32_t n = counts[rank];
        const uint32_t next = base + n;
        if (n && next > begin) {
            const uint32_t a = base < begin ? begin - base : 0;
            const uint32_t b = next < end ? n : end - base;
            const auto* row = scores + (rank << 11);
            uint32_t lo = b, hi = b, pivot = 0;
            if (n < 512) {
                pivot = row[n];
                if (row[b - 1] == pivot) {
                    lo = 0;
                    uint32_t h = b - 1;
                    while (lo < h) {
                        const uint32_t mid = (lo + h) >> 1;
                        if (row[mid] == pivot)
                            h = mid;
                        else
                            lo = mid + 1;
                    }
                    hi = n + 1;
                    h = 512;
                    while (hi < h) {
                        const uint32_t mid = (hi + h) >> 1;
                        if (row[mid] == pivot)
                            hi = mid + 1;
                        else
                            h = mid;
                    }
                }
            }
            uint32_t j = a;
            const uint32_t slot = rank << 10;
            for (; j + 4 <= lo; j += 4) {
                const uint32_t s = slot + j;
                const uint32_t v0 = fetch(s), v1 = fetch(s + 1), v2 = fetch(s + 2), v3 = fetch(s + 3);
                if constexpr (keep_positions) {
                    positions[base + j] = s;
                    positions[base + j + 1] = s + 1;
                    positions[base + j + 2] = s + 2;
                    positions[base + j + 3] = s + 3;
                }
                ids[base + j] = 0x3f800000u | v0;
                ids[base + j + 1] = 0x3f800000u | v1;
                ids[base + j + 2] = 0x3f800000u | v2;
                ids[base + j + 3] = 0x3f800000u | v3;
            }
            auto emit = [&](uint32_t index) {
                const uint32_t s = slot + index;
                const uint32_t value = fetch(s);
                if constexpr (keep_positions)
                    positions[base + j] = s;
                ids[base + j] = 0x3f800000u | value;
                ++j;
            };
            while (j < lo) emit(j);
            if (j < b) {
                {
                    tied(lo, hi, j - lo, b - lo, (pivot & 0x8000u) != 0, emit);
                }
            }
        }
        base = next;
    }
}
}  // namespace indexer::ranked_prefix
