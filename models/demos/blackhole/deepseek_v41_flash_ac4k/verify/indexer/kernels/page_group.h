// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include "row_extent.h"

namespace indexer {
struct PageGroup {
    uint32_t first, count;
};

// When all 32 heads are free after delivering QI, give every live row one
// presorter, then split the longest per-lane list for a whole slot at
// a time. Only the last allocation can split a slot. This is independent
// of TP rank and of the layer within the r=1 group, so L20 can leave a
// bitmap at each of the same destinations that later filter its scores.
// Match the head cutoff in projection.py. Each row can wake four
// presort workers, including the zero-length headers on an idle TP8.
template <uint32_t users, bool local = false, uint32_t capacity = (users == 1 ? 24 : 32), typename Control>
inline PageGroup page_group(Control ctrl, uint32_t user, uint32_t row, uint32_t ratio) {
    static_assert(users == 1 || users == 2 || users == 4);
    uint32_t rows[users], pages[users], ways[users], extra[users] = {};
    static_assert(capacity <= 32 && capacity <= users * 6 * 4 && (local || capacity >= users * 6));
    uint32_t remaining = capacity;
#pragma GCC unroll 4
    for (uint32_t u = 0; u < users; ++u) {
        const uint32_t n = ctrl[16 * u] ? ctrl[16 * u + 1] : 0;
        const uint32_t end = n ? (ctrl[16 * u + 2] + visible_rows(ctrl + 16 * u)) / ratio : 0;
        pages[u] = (end + 4095) >> 12;
        rows[u] = end > 512 ? n : 0;
        // The reduced pool starts with local sort on each ranker. A
        // row can receive zero to four external workers. No head used
        // for gate reduction is ever a target, even for a zero header.
        ways[u] = !local || capacity == 32;
        remaining -= ways[u] * rows[u];
    }
    if constexpr (local && users == 4 && capacity == 32) {
        // Fewer than two heads per row. The shortest slots can use the
        // ranker's own DST, keeping the rest on the projection cores.
        // Keep eight external rows so that every head has a destination.
        // Avoid very short slots which can require full-width padding.
        if (remaining < 16) {
            uint32_t longest = 0;
            for (uint32_t u = 0; u < users; ++u)
                if (pages[u] > longest)
                    longest = pages[u];
            for (;;) {
                uint32_t best = users;
                for (uint32_t u = 0; u < users; ++u) {
                    if (rows[u] && remaining + rows[u] <= 24 && pages[u] >= 3 && pages[u] * 3 <= longest &&
                        (best == users || pages[u] < pages[best]))
                        best = u;
                }
                if (best == users)
                    break;
                remaining += rows[best];
                rows[best] = 0;
            }
        }
    }
    while (remaining) {
        uint32_t best = users;
#pragma GCC unroll 4
        for (uint32_t u = 0; u < users; ++u) {
            if (!rows[u] || ways[u] == 4)
                continue;
            if (best == users) {
                best = u;
                continue;
            }
            // A single external lane takes over one local sort. Both
            // sort the same number of pages. For equal loads prefer
            // the row still sharing its ranker with merge work.
            const uint32_t a = pages[u] * (ways[best] ? ways[best] : 1);
            const uint32_t b = pages[best] * (ways[u] ? ways[u] : 1);
            if (a > b || (capacity < 32 && a == b && !ways[u] && ways[best]))
                best = u;
        }
        if (best == users)
            break;
        if (remaining < rows[best]) {
            extra[best] = remaining;
            remaining = 0;
        } else {
            ++ways[best];
            remaining -= rows[best];
        }
    }
    uint32_t first = 0, idle = 0;
    for (uint32_t u = 0; u < user; ++u) {
        first += rows[u] * ways[u] + extra[u];
        idle += 6 - rows[u];
    }
    if (row < rows[user]) {
        const uint32_t n = ways[user] + (row < extra[user]);
        return {n ? first + row * ways[user] + (row < extra[user] ? row : extra[user]) : capacity, n};
    }
    // Every unused head still needs exactly one zero-length header.
    // Idle rankers deliver them, never more than four per ranker.
    const uint32_t offset = 4 * (idle + row - rows[user]);
    if (offset >= remaining)
        return {capacity, 0};
    const uint32_t n = remaining - offset;
    return {capacity - remaining + offset, n < 4 ? n : 4};
}
// The later presort pool is a suffix of the one used at L20. Return
// the relative destination and fan-out packed into CB9[12] on L20.
template <uint32_t users, uint32_t current, uint32_t remaining, typename Control>
inline uint32_t retained_group(Control ctrl, uint32_t user, uint32_t row) {
    static_assert(remaining < current && current <= 32);
    const auto next = page_group<users, true, remaining>(ctrl, user, row, 1);
    return ((current - remaining + next.first) << 8) | next.count;
}
}  // namespace indexer
