// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ranked_prefix.h"

using ResolvePtr = volatile tt_l1_ptr uint32_t*;

// Each lookup is source*1024 plus a physical slot or local rank. A short row
// still has a 4096-byte stride, i.e. 2048 halfwords per source.
// Once the score wins, even 0xffff is a valid local slot.
template <class Run>
inline void with_packet_ids(uint32_t packets, bool narrow, Run run) {
    constexpr uint32_t score_bytes = 1024;
    if (narrow) {
        const auto* slots = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(packets + score_bytes);
        run([&](uint32_t i) { return (uint32_t(slots[i + (i & 0x1c00u)]) << 3) | (i >> 10); });
        return;
    }
    const auto* src = reinterpret_cast<ResolvePtr>(packets + score_bytes);
    run([&](uint32_t i) { return src[i]; });
}

// A presorted page carries twice as many score bytes, including its tags.
// The position decoder supplies either the original source positions
// or the complete word offsets into the native ID table.
template <uint32_t begin, uint32_t end>
inline void decode_positions(uint32_t packets, ResolvePtr pos, ResolvePtr tmp, bool narrow) {
    static_assert(begin % 4 == 0 && end % 4 == 0 && end <= 512);
    // Issue independent L1 reads before consuming their results. No
    // thread can see this destination span until its lane has finished.
    auto run = [&](auto fetch) {
        for (uint32_t j = begin; j < end; j += 4) {
            const uint32_t a = pos[j], b = pos[j + 1], c = pos[j + 2], d = pos[j + 3];
            const uint32_t w = fetch(a), x = fetch(b), y = fetch(c), z = fetch(d);
            tmp[j] = 0x3f800000 | w;
            tmp[j + 1] = 0x3f800000 | x;
            tmp[j + 2] = 0x3f800000 | y;
            tmp[j + 3] = 0x3f800000 | z;
        }
    };
    const auto* slot = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(packets + 1024);
    constexpr uint32_t score_bytes = 1024, source_stride = 256;
    const auto* src = reinterpret_cast<ResolvePtr>(packets + score_bytes);
    if (narrow) {
        run([&](uint32_t i) {
            i &= 4095;
            const uint32_t source = i >> 9;
            return (uint32_t(slot[i + (source << 10)]) << 3) | source;
        });
    } else {
        run([&](uint32_t i) {
            i &= 4095;
            return src[i + (i >> 9) * source_stride];
        });
    }
}

// CB9[24:32] is outside the controls and the two presort headers.
// The reader clears the flags before pushing CB9. The writer releases
// the five slices once the positions or exact prefix lengths are visible.
inline void init_positions(ResolvePtr meta) {
    for (uint32_t i = 27; i < 32; ++i) meta[i] = 0;
}

template <uint32_t lane>
inline void share_positions(ResolvePtr meta) {
    static_assert(lane < 5);
    if constexpr (lane == 0)
        meta[27] = 1;
    else
        while (!meta[27]) {
            asm volatile("fence" ::: "memory");
        }
    constexpr uint32_t begin = lane * 128 / 5 * 4, end = (lane + 1) * 128 / 5 * 4;
    const bool narrow = meta[8];
    with_packet_ids(meta[24], narrow, [&](auto fetch) {
        auto* positions = reinterpret_cast<ResolvePtr>(meta[25]);
        auto* output = reinterpret_cast<ResolvePtr>(meta[26]);
        // CB18 stays live as the tie-correction workspace through the gather.
        constexpr bool keep_positions = true;
        indexer::ranked_prefix::gather<begin, end, keep_positions>(
            positions + 512, reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta[24]), positions, output, fetch);
    });
    if constexpr (lane == 0) {
        for (uint32_t i = 28; i < 32; ++i)
            while (!meta[i]) {
                asm volatile("fence" ::: "memory");
            }
    } else {
        meta[27 + lane] = 1;
    }
}
