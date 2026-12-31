// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer::prefix_merge {
// Each lane contains a BF16 score and its unchanged 14-bit comparison
// tag. Preserve the sign of zero and reverse the low bits for negatives.
constexpr uint32_t order(uint32_t word) { return word ^ (0x80000000u | (0u - (word >> 31))); }

constexpr uint32_t source(uint32_t ordered) { return ((ordered >> 11) ^ ((ordered >> 31) ? 0u : 7u)) & 7u; }

// The owner's first two faces descend. All seven peer packets ascend.
// The 512 labels within the two faces are stored transposed.
constexpr uint32_t offset(uint32_t owner, uint32_t rank, uint32_t index) {
    const uint32_t x = ((index & 31) << 4) | (index >> 5);
    return (rank << 10) | (x ^ (rank == owner ? 0 : 511u));
}

// Same mapping as gather_native_ids. Point into the untransposed
// second half of the packet, relative to the first source's ID table.
constexpr uint32_t native(uint32_t tag) { return ((tag >> 1) & 0x1de7u) | ((tag & 1u) << 4) | ((tag >> 7) & 8u); }

constexpr uint32_t larger(uint32_t a, uint32_t b) { return a > b ? a : b; }

// The largest 64th score has at most 8*63 predecessors. All entries
// above it are certainly selected. Test the other seven lists at
// offsets 47 and 31. A list with the same score as the
// pivot is ordered by its source bits, independent of the low tag.
// The winning list contributes exactly 64 to this initial lower bound.
template <class Read>
inline uint32_t seed_cursors(Read read, uint32_t (&taken)[8]) {
    uint32_t boundary[8];
#pragma GCC unroll 8
    for (uint32_t rank = 0; rank < 8; ++rank) boundary[rank] = read((rank << 11) + 63);
    const uint32_t lo = larger(larger(boundary[0], boundary[1]), larger(boundary[2], boundary[3]));
    const uint32_t hi = larger(larger(boundary[4], boundary[5]), larger(boundary[6], boundary[7]));
    const uint32_t pivot = larger(lo, hi), leader = source(pivot);
    uint32_t total = 0;
#pragma GCC unroll 8
    for (uint32_t rank = 0; rank < 8; ++rank) {
        const uint32_t base = rank << 11;
        const uint32_t n = rank == leader ? 64 : read(base + 47) > pivot ? 48 : read(base + 31) > pivot ? 32 : 0;
        taken[rank] = base + n;
        total += n;
    }
    // 64 + 7*48 = 400 is the original count before the 8-entry steps.
    return (400 - total) >> 4;
}

template <bool cursor = false, bool seeded = false, class Read, class Dest>
inline void select_by(Read read, Dest counts) {
    static_assert(!seeded || cursor);
    uint32_t taken[8] = {}, keys[8];
    // Cursor mode carries the next halfword offset as a single integer.
    // Bits 13:11 are the source. A list contributes at most 512 items.
    uint32_t pass32 = 7, pass16 = 7, first = 64;
    if constexpr (seeded) {
        const uint32_t missing = seed_cursors(read, taken);
        // Replace two 16-entry rounds by one 32-entry round only if
        // at least 112+9*16 = 256 spots remain (rank bound 249).
        // For the final 16-entry round, 128 remain (rank bound 121).
        pass32 = missing >= 9 ? (missing - 7) >> 1 : 0;
        pass16 = missing - 2 * pass32;
        first = pass32 ? 32 : pass16 ? 16 : 8;
    } else if constexpr (cursor) {
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) taken[i] = i << 11;
    }
    auto endpoint = [&](uint32_t i, uint32_t s) {
        if constexpr (cursor)
            return read(taken[i] + s - 1);
        else
            return read(i, taken[i] + s - 1);
    };
    // Consider the step-th unselected element of each list. At most
    // 8*(step-1) remaining elements can precede the largest of these
    // endpoints. If more spots remain, all 'step' elements from the
    // winning list therefore belong to the answer, even for equal BF16
    // scores. Different sources always have distinct comparison keys.
    // Within a source only the number taken is needed here.
    //
    // The unseeded schedule takes 1 block of 64, 7 each of 32,16,8
    // and 8 each of 4,2,1. Both schedules have 112 left at step 8.
    // At step 4 there are 56 spots left. The eighth endpoint has
    // rank at most 25 among 28. At step 2 it is at most 9 of 10.
    // Read 8 initial endpoints per level. Only the winner advances.
    for (uint32_t step = first; step; step >>= 1) {
#pragma GCC unroll 8
        for (uint32_t rank = 0; rank < 8; rank++) keys[rank] = endpoint(rank, step);
        uint32_t passes = step == 64 ? 1 : step < 8 ? 8 : 7;
        if constexpr (seeded)
            passes = step == 32 ? pass32 : step == 16 ? pass16 : passes;
        for (uint32_t i = 0;; ++i) {
            const uint32_t lo = larger(larger(keys[0], keys[1]), larger(keys[2], keys[3]));
            const uint32_t hi = larger(larger(keys[4], keys[5]), larger(keys[6], keys[7]));
            const uint32_t winner = larger(lo, hi);
            uint32_t rank;
            if constexpr (cursor) {
                // Undo the sign ordering of just the low field. The
                // endpoint already includes the winning step, avoiding
                // another dependent load of taken[rank].
                const uint32_t last = (winner ^ ((winner >> 31) - 1)) & 0x3fffu;
                rank = last >> 11;
                taken[rank] = last + 1;
            } else {
                rank = source(winner);
                taken[rank] += step;
            }
            if (i + 1 == passes)
                break;
            keys[rank] = endpoint(rank, step);
        }
    }
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; i++) counts[i] = cursor ? (taken[i] & 1023u) : taken[i];
}

template <class Packet, class Dest>
inline void select(Packet packets, uint32_t owner, Dest counts) {
    uint32_t mask[8];
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; i++) mask[i] = (i << 10) | (i == owner ? 0u : 511u);
    select_by(
        [&](uint32_t i, uint32_t j) {
            const uint32_t ordinal = ((j << 4) | (j >> 5)) & 511;
            return order(packets[mask[i] ^ ordinal]);
        },
        counts);
}

template <uint32_t begin, uint32_t end, class Counts, class Packet, class Output, class Fetch>
inline void gather(Counts counts, Packet packets, uint32_t owner, Output positions, Output ids, Fetch fetch) {
    static_assert(begin < end && end <= 512);
    uint32_t base = 0;
    for (uint32_t rank = 0; rank < 8 && base < end; rank++) {
        const uint32_t next = base + counts[rank];
        const uint32_t a = base < begin ? begin : base;
        const uint32_t b = next < end ? next : end;
        // A run within the 32-column face layout has a constant
        // stride. Issue dependent reads for four columns together.
        const int32_t delta = rank == owner ? 16 : -16;
        uint32_t i = a;
        while (i < b) {
            const uint32_t start = i - base;
            const uint32_t count = 32 - (start & 31);
            const uint32_t stop = i + count < b ? i + count : b;
            auto src = packets + offset(owner, rank, start);
            while (i + 4 <= stop) {
                const uint32_t s0 = native(src[0]), s1 = native(src[delta]), s2 = native(src[2 * delta]),
                               s3 = native(src[3 * delta]);
                const uint32_t v0 = fetch(s0), v1 = fetch(s1), v2 = fetch(s2), v3 = fetch(s3);
                positions[i] = s0;
                positions[i + 1] = s1;
                positions[i + 2] = s2;
                positions[i + 3] = s3;
                ids[i] = 0x3f800000u | v0;
                ids[i + 1] = 0x3f800000u | v1;
                ids[i + 2] = 0x3f800000u | v2;
                ids[i + 3] = 0x3f800000u | v3;
                i += 4;
                if (i < stop)
                    src += 4 * delta;
            }
            while (i < stop) {
                const uint32_t slot = native(*src);
                const uint32_t value = fetch(slot);
                positions[i] = slot;
                ids[i] = 0x3f800000u | value;
                if (++i < stop)
                    src += delta;
            }
        }
        base = next;
    }
}
}  // namespace indexer::prefix_merge
