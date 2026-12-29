// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace route_topk {
inline uint32_t ordered_key(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

// Insertion is strict. Traversal and merging both start with lower expert IDs.
struct Candidates {
    uint32_t keys[6] = {};
    uint32_t ids[6] = {};

    inline void insert(uint32_t key, uint32_t id) {
        if (key <= keys[5]) {
            return;
        }
        uint32_t j = 5;
        while (j > 0 && key > keys[j - 1]) {
            keys[j] = keys[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        keys[j] = key;
        ids[j] = id;
    }

    template <uint32_t begin, uint32_t end, typename Word>
    inline void scan_four(Word* ranks, uint32_t first_expert = 0) {
        static_assert((end - begin) % 4 == 0);
#ifdef MOE_WINDOW_ARG
        // Once the sixth rank is nonnegative, negative ranks cannot enter.
        // Signed FP32 bit order then gives the same rejection test.
        if (keys[5] >= 0x80000000u) {
            for (uint32_t i = begin; i < end; i += 4) {
                const int32_t a = ranks[i], b = ranks[i + 1], c = ranks[i + 2], d = ranks[i + 3];
                const int32_t threshold = keys[5] ^ 0x80000000u;
                if (__builtin_expect(a > threshold || b > threshold || c > threshold || d > threshold, 0)) {
                    if (a > threshold) insert(a ^ 0x80000000u, first_expert + i);
                    if (b > threshold) insert(b ^ 0x80000000u, first_expert + i + 1);
                    if (c > threshold) insert(c ^ 0x80000000u, first_expert + i + 2);
                    if (d > threshold) insert(d ^ 0x80000000u, first_expert + i + 3);
                }
            }
            return;
        }
#endif
        for (uint32_t i = begin; i < end; i += 4) {
            const uint32_t a = ordered_key(ranks[i]), b = ordered_key(ranks[i + 1]);
            const uint32_t c = ordered_key(ranks[i + 2]), d = ordered_key(ranks[i + 3]);
            const uint32_t threshold = keys[5];
            if (__builtin_expect(a > threshold || b > threshold || c > threshold || d > threshold, 0)) {
                insert(a, first_expert + i);
                insert(b, first_expert + i + 1);
                insert(c, first_expert + i + 2);
                insert(d, first_expert + i + 3);
            }
        }
    }
};

// Each stripe emits three six-word arrays (keys, expert IDs, unbiased FP32 score
// bits). The 96-byte stride keeps the next stripe aligned for NoC access.
constexpr uint32_t candidate_words = 18, stripe_stride_words = 24;
// Keep the three current keys/IDs live and advance just the winning stripe. The
// output score follows its expert directly to the row owner in strict rank order.
template <bool keep_keys = false, typename Word>
inline void merge_three_cached(Word* records, uint32_t (&ids)[6], uint32_t* scores, uint32_t* keys = nullptr) {
    struct Head {
        Word* entry;
        uint32_t key;
        uint32_t id;
        explicit Head(Word* base) : entry(base), key(base[0]), id(base[6]) {}
        bool precedes(const Head& other) const { return key > other.key || (key == other.key && id < other.id); }
        void advance() {
            ++entry;
            key = entry[0];
            id = entry[6];
        }
    };
    Head a(records), b(records + stripe_stride_words), c(records + 2 * stripe_stride_words);
    for (uint32_t j = 0; j < 6; ++j) {
        Head& best_ab = a.precedes(b) ? a : b;
        Head& winner = best_ab.precedes(c) ? best_ab : c;
        if constexpr (keep_keys) {
            keys[j] = winner.key;
        }
        ids[j] = winner.id;
        scores[j] = winner.entry[12];
        if (j < 5) {
            winner.advance();
        }
    }
}

}  // namespace route_topk
