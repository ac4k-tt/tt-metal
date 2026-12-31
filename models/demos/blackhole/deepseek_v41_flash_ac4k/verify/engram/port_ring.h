// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace engram {
// In the 64 KiB port CB7, header storage starts at 12 KiB. With an
// inline header the separate templates end by 14 KiB. The 8/16 payload
// slots are independent of the smaller set of active read transactions.
template <uint32_t Bytes, bool Full, bool Linear>
struct PortRing {
    static_assert(!Full || Bytes == 3072 || Bytes == 6144);
    static constexpr uint32_t slots = Full ? 49152 / Bytes : 6;
    static constexpr uint32_t headers = 12288;
    static constexpr uint32_t start = Full && Linear ? 14336 : 16384;
    static constexpr uint32_t pitch = Bytes + (Linear ? 128 : 0);
    static_assert(headers + slots * 128 <= start);
    static_assert(start + slots * pitch <= 65536);
    static constexpr uint32_t tags = slots > 8 ? 8 : slots;
    static constexpr uint32_t trid(uint32_t i) { return i % tags + 1; }

    // First issue index that could overwrite a previously submitted
    // header or payload. Only a confirmed flush advances this boundary.
    uint32_t limit = slots;
    // Only yield to a live head. With an empty lookahead queue we must
    // make forward progress through a blocking flush instead.
    constexpr bool can_defer(uint32_t sent, uint32_t next) const { return next == limit && next > sent; }
    constexpr bool poll(uint32_t sent, uint32_t next, uint32_t count, uint32_t distance = 2) const {
        return limit < count && next + distance >= limit && sent + slots > limit;
    }
    constexpr void flushed(uint32_t sent) { limit = sent + slots; }
};
}  // namespace engram
