// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
struct Lane {
    uint32_t user;
    uint32_t index;
    uint32_t workers;
};

// Approximate the ranking work that remains after a slot has finished
// writing its last score. Costs are in groups of 4 x 32 scores. The
// calibration gives the number of 512-element rebuilds in the time for
// one six-row group. Four rows take proportionally less compute time.
template <uint32_t rebuild_rate, uint32_t units = 1>
inline uint32_t extra_groups(uint32_t groups, uint32_t largest, uint32_t rows) {
    if constexpr (!rebuild_rate)
        return 0;
    if (!groups)
        return 0;
    const uint32_t cost = rows == 4 ? (rebuild_rate * 2 + 1) / 3 : rebuild_rate;
    constexpr uint32_t page = 4 * units;
    const uint32_t pages = (largest + page - 1) / page - (groups + page - 1) / page;
    return (pages * units + cost / 2) / cost;
}

// K is common to all active slots. Minimize the longest sequence of
// equally sized groups while keeping every core on a single slot. No
// inter-worker exchange or modification of the kernel range is needed.
template <uint32_t U, uint32_t workers, uint32_t rebuild_rate = 0, uint32_t units = 1>
inline Lane assign(const uint32_t (&groups)[U], uint32_t worker, uint32_t rows = 6) {
    static_assert(workers >= U);
    static_assert(units == 1 || units == 4);
    uint32_t total = 0, active = 0, largest = 0;
    for (uint32_t j = 0; j < U; ++j) {
        total += groups[j];
        if (groups[j] > largest)
            largest = groups[j];
        active += groups[j] != 0;
    }
    if (!total)
        return {0, worker, workers};
    auto div_up = [](uint32_t n, uint32_t d) { return (n + d - 1) / d; };
    uint32_t tail[U]{}, max_tail = 0;
    if constexpr (rebuild_rate) {
        for (uint32_t j = 0; j < U; ++j) {
            tail[j] = extra_groups<rebuild_rate, units>(groups[j], largest, rows);
            if (tail[j] > max_tail)
                max_tail = tail[j];
        }
    }
    // At the upper bound, rounding the positive shares up adds strictly
    // less than 'active'. The integral sum cannot exceed 'workers'.
    uint32_t lo = div_up(total, workers), hi = div_up(total, workers + 1 - active);
    if (lo <= max_tail)
        lo = max_tail + 1;
    hi += max_tail;
    uint32_t minimum[U];
    for (;;) {
        uint32_t mid = (lo + hi) / 2, used = 0;
        for (uint32_t j = 0; j < U; ++j) {
            minimum[j] = div_up(groups[j], mid - tail[j]);
            used += minimum[j];
        }
        if (lo == hi) {
            uint32_t begin = 0, prefix = 0, assigned = 0;
            for (uint32_t j = 0; j < U; ++j) {
                prefix += groups[j];
                const uint32_t cumulative_extra = (workers - used) * prefix / total;
                const uint32_t lanes = minimum[j] + cumulative_extra - assigned;
                if (worker < begin + lanes)
                    return {j, worker - begin, lanes};
                begin += lanes;
                assigned = cumulative_extra;
            }
            __builtin_unreachable();
        }
        if (used <= workers)
            hi = mid;
        else
            lo = mid + 1;
    }
}
}  // namespace indexer
