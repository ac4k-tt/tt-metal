// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace route_normalize {
inline uint32_t bits(float x) {
    union {
        float f;
        uint32_t u;
    } value{x};
    return value.u;
}

inline float score_denominator(const float (&values)[6]) {
    // Each positive score in [0.25, 8) is an exact integer multiple of 2^-25.
    // With six such scores the running sum and the rounding bias fit in uint32_t.
    constexpr unsigned base_exponent = 125;
    uint32_t sum = 0;
    for (unsigned j = 0; j < 6; ++j) {
        const uint32_t word = bits(values[j]);
        const unsigned shift = (word >> 23) - base_exponent;
        if (shift > 4) {
            float fallback = 0.0f;
            for (float value : values) {
                fallback += value;
            }
            return fallback + 1e-20f;
        }
        const uint32_t significand = (word & 0x7fffffu) | 0x800000u;
        sum += significand << shift;
        if (j != 0) {
            // Restore FP32 precision *after this addition*. Once two scores
            // have been added, sum >= 2^24 and discard is at least one bit.
            const unsigned discard = 8u - __builtin_clz(sum);
            const unsigned unit = 1u << discard;
            const unsigned retained_lsb = (sum >> discard) & 1u;
            sum = (sum + (unit / 2 - 1) + retained_lsb) & ~(unit - 1);
        }
    }
    // Six terms sum to at least 1.5: adding 1e-20f is below half an FP32
    // ulp. Recompute the exponent in case the last rounding crossed a binade.
    const unsigned discard = 8u - __builtin_clz(sum);
    const uint32_t word = ((base_exponent + discard - 1u) << 23) + (sum >> discard);
    union {
        uint32_t u;
        float f;
    } result{word};
    return result.f;
}

// Keep the rare original divide out of the caller's six-weight loop. The
// fixed image enables reciprocal-math and otherwise hoists 1/d even on hits.
__attribute__((noinline)) inline uint16_t conventional(float x, float denominator) {
    volatile float divided = x / denominator;
    const uint32_t value = bits(divided * 1.5f);
    return static_cast<uint16_t>((value + 0x7fffu + ((value >> 16) & 1u)) >> 16);
}

struct RowDenominator {
    float value;
    uint32_t reciprocal;
    explicit RowDenominator(float sum) : value(sum) {
        const uint32_t mb = (bits(sum) & 0x7fffffu) | 0x800000u;
        const uint32_t seed = UINT32_MAX / (mb >> 8);
        // In low 32 bits this is 2^40 - mb*seed. Its magnitude is below 2^26.
        const int32_t error = static_cast<int32_t>(0u - mb * seed);
        const int64_t correction = static_cast<int64_t>(error) * static_cast<int32_t>(seed << 6);
        reciprocal = (seed << 14) + static_cast<uint32_t>(correction >> 32);
    }
};

struct QuotientRemainder {
    uint32_t quotient;
    uint32_t remainder;
};

inline QuotientRemainder divide_with_reciprocal(uint32_t numerator, uint32_t divisor, uint32_t reciprocal) {
    // reciprocal=floor((2^32-1)/divisor) differs from 2^32/divisor by at most one.
    // As numerator < 2^32, the high product is the true quotient or one below it.
    const uint32_t low = static_cast<uint32_t>((static_cast<uint64_t>(numerator) * reciprocal) >> 32);
    const uint32_t remainder = numerator - low * divisor;
    if (remainder >= divisor) {
        return {low + 1, remainder - divisor};
    }
    return {low, remainder};
}

inline uint16_t normalized_weight(float x, const RowDenominator& row) {
    const float denominator = row.value;
    const uint32_t a = bits(x), b = bits(denominator);
    const uint32_t ax = a >> 23, bx = b >> 23;
    if (ax - 1u >= 254u || bx - 1u >= 254u) {
        return conventional(x, denominator);
    }
    const uint32_t ma = (a & 0x7fffffu) | 0x800000u;
    // Q28 approximates 3*ma/mb. A shared Newton step bounds its error below
    // 5 Q28 units; two normal FP32 roundings add less than 193 more units.
    const uint32_t triple_scaled = (3u * ma) << 6;
    const uint32_t q28 = static_cast<uint32_t>((static_cast<uint64_t>(triple_scaled) * row.reciprocal) >> 32);
    const uint32_t leading = __builtin_clz(q28);
    const int exponent = static_cast<int>(ax) - static_cast<int>(bx) + 2 - static_cast<int>(leading);
    const uint32_t sig = q28 << leading;
    // leading <= 3. Protect both sides of each BF16 midpoint by 2048
    // normalized units. A binade crossing this close to a power rounds to it.
    const uint32_t midpoint_distance = (sig & 0xffffffu) - (0x800000u - 2048u);
    if (static_cast<uint32_t>(exponent + 124) > 248u || midpoint_distance <= 4096u) {
        return conventional(x, denominator);
    }
    const uint32_t rounded = ((sig >> 23) + 1u) >> 1;
    return static_cast<uint16_t>((exponent + 126) * 128 + rounded);
}
}  // namespace route_normalize
