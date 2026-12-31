// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace engram {
// Two adjacent workers produce disjoint halves of a 128-column page.
// Both keep the original rev25 K phase for each output column. Worker
// 24 retains one full page and the rotating bank suffix.
struct Halves {
    static constexpr uint32_t passes(uint32_t id) { return id == 24 ? 1 : 2; }
    static constexpr uint32_t width(uint32_t id) { return id == 24 ? 4 : 2; }
    static constexpr uint32_t column(uint32_t id, uint32_t pass) { return id == 24 ? 96 : id * 2 + pass * 48; }
    static constexpr uint32_t tile(uint32_t id, uint32_t phase, uint32_t pass) {
        return id == 24 ? 48 * 48 + (phase / 8) * 16 : ((id % 3) * 96 + pass * 48 + (phase % 2) * 24 + phase / 2) * 8;
    }

    // Two adjacent 12.75 KiB reads fill three 8.5 KiB slots. Slot
    // one contains parts of both transactions. Retire the two TRIDs
    // in order before exposing it, then slot two is already complete.
    static constexpr uint32_t packet = 12 * 1088;
    static constexpr bool issue(uint32_t id, uint32_t step) { return id == 24 || step % 3 != 2; }
    static constexpr uint32_t reserve(uint32_t id, uint32_t step) { return id != 24 && step % 3 != 2 ? 2 : 1; }
    static constexpr uint32_t prefix(uint32_t step) { return step % 3 == 1 ? 4 * 1088 : 0; }

    // A W slot contains eight tiles. One physical ring holds seven slots,
    // consumed as 14+14+14+14 tiles. Both passes use the original DRAM
    // ranges, so the break after 24 steps cuts a ring into 3 and 4 slots.
    // Complete those short spans with triples and one eight-tile command.
    // Index by the logical step that must wait for this read. An empty
    // entry needs no TRID because the previous command filled the slot.
    struct Read {
        uint8_t target, skip, count;
    };
    // Full rings allow 15 tiles per packet (16,320 bytes). Moving the
    // three spare tiles to either edge preserves both the first slot
    // covered by each request and its last slot. Keep the shorter runs
    // at the boundaries of the two passes unchanged.
    template <uint32_t Head, bool FirstOnly>
    static constexpr Read seven_plan(uint32_t pass, uint32_t step) {
        static_assert(Head == 11 || Head == 14 || Head == 15);
        constexpr uint32_t mid = Head == 14 ? 14 : 15;
        constexpr uint32_t end = Head + 2 * mid;
        constexpr Read ring[7] = {
            {0, 0, Head},
            {Head, Head - 8, mid},
            {},
            {Head + mid, Head + mid - 24, mid},
            {},
            {end, end - 40, 56 - end},
            {}};
        if constexpr (FirstOnly) {
            if (!pass && step < 7)
                return ring[step];
            return seven_plan<14, false>(pass, step);
        }
        constexpr Read triple[3] = {{0, 0, 12}, {12, 4, 12}, {}};
        const uint32_t t = pass * 24 + step;
        if (t < 21 || (t >= 28 && t < 42))
            return ring[t % 7];
        if (t == 27)
            return {48, 0, 8};
        const auto offset = (t < 28 ? t - 21 : t - 42);
        Read r = triple[offset % 3];
        if (offset >= 3 && r.count)
            r.target += 24;
        return r;
    }

    static constexpr Read seven(uint32_t pass, uint32_t step) { return seven_plan<14, false>(pass, step); }

    // Exclusive end measured from this step's eight-tile slot. Even an
    // already covered step must keep its slot until the consumer pops it.
    static constexpr uint32_t seven_reserve(uint32_t pass, uint32_t step) {
        const auto r = seven(pass, step);
        return r.count ? (r.skip + r.count + 7u) / 8u : 1u;
    }

    // Each path fetches 24 groups once in first-page order. The second
    // page starts halfway around that same circular sequence.
    static constexpr uint32_t producer(uint32_t id, uint32_t i, uint32_t path, uint32_t pass = 0) {
        return 2 * ((i + pass * 12 + (id == 24 ? 0 : id / 2)) % 24) + path;
    }
    static constexpr uint32_t cached(uint32_t phase, uint32_t pass) { return (phase / 2 + pass * 12) % 24; }
    template <typename Notify>
    static inline void publish(uint32_t worker, uint32_t i, Notify notify) {
        const uint32_t page = (worker / 2 + 24 - i) % 24;
        if (page >= 12)
            return;
        notify(2 * page);
        notify(2 * page + 1);
        if (page == 0)
            notify(24);
    }
};

// Split only the last 48 output tiles. Workers 2p, 2p+1, 2p+12 and
// 2p+13 supply the four consecutive columns of pages p+12 and p+18.
// One physical eight-tile W slot now holds two K phases of one column.
// Phases of a given parity remain adjacent in GDDR. Never reorder the
// alternating even / odd K sequence seen by the multiply-accumulator.
template <bool HighFirst>
struct ThirdTail {
    static constexpr uint32_t passes(uint32_t id) { return id == 24 ? 1 : 3; }
    static constexpr uint32_t width(uint32_t id, uint32_t pass) { return pass ? 1 : Halves::width(id); }
    static constexpr uint32_t column(uint32_t id, uint32_t pass) {
        if (!pass)
            return Halves::column(id, 0);
        const uint32_t group = ((pass == 1) == HighFirst) ? 18 : 12;
        return (group + (id / 2) % 6) * 4 + 2 * (id / 12) + id % 2;
    }
    static constexpr uint32_t cached(uint32_t id, uint32_t phase, uint32_t pass) {
        const uint32_t shift = pass ? column(id, pass) / 4 - id / 2 : 0;
        return (phase / 2 + shift) % 24;
    }
    static constexpr uint32_t offset(uint32_t phase, uint32_t pass) { return pass && (phase & 2) ? 4 : 0; }
    static constexpr uint32_t tile(uint32_t id, uint32_t phase, uint32_t pass) {
        return Halves::tile(id, phase + (pass == 2 ? 24 : 0), pass != 0);
    }
    static constexpr Halves::Read seven(uint32_t pass, uint32_t step) {
        return Halves::seven(pass != 0, step + (pass == 2 ? 12 : 0));
    }
    static constexpr uint32_t seven_reserve(uint32_t pass, uint32_t step) {
        return Halves::seven_reserve(pass != 0, step + (pass == 2 ? 12 : 0));
    }
};

}  // namespace engram
