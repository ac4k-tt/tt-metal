// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace engram {
inline constexpr bool folded_kv = true;
inline constexpr uint32_t inbox_tiles = folded_kv ? 3 : 4;

// Each 128-column block is represented by three BF16 tiles on the link.
// The last one of the four logical tiles occupies the six unused face
// tails of the other three. A BF16 SFPU vector occupies 64 source bytes.
template <uint32_t bytes>
struct DensePacket {
    static_assert(bytes == 1024 || bytes == 2048);
    static constexpr uint32_t unit = bytes / 8;
    static constexpr uint32_t left = bytes == 1024 ? 3 : 5;

    static constexpr uint32_t source(uint32_t f) { return f + (f >= left); }
    static constexpr uint32_t gap(uint32_t f) { return (f / 2) * 8 + ((f & 1) ? 7 : left); }

    // Call only for logical rows 0..11 or 0..23, respectively.
    static constexpr uint32_t fourth(uint32_t offset) {
        const uint32_t u = offset / unit;
        return gap(u - (u > left)) * unit + offset % unit;
    }

    // Sparse packets enter through CB7. Keep their wire layout and split
    // only the runs crossing a physical hole in the fourth logical tile.
    template <typename Copy>
    static inline void place(uint32_t k, uint32_t face, uint32_t src, uint32_t count, Copy copy) {
        if (k < 3) {
            copy(k * bytes + face, src, count);
            return;
        }
        while (count) {
            const uint32_t rest = unit - face % unit;
            const uint32_t n = count < rest ? count : rest;
            copy(fourth(face), src, n);
            face += n;
            src += n;
            count -= n;
        }
    }
};

// Full K=3 has four rows per slot. Only slot 1 of the last logical
// tile straddles two holes, at byte 256 within each face. Group the
// four split reads so the caller changes packet size just once.
template <uint32_t slots, bool planar>
struct FullK3Inbox {
    static_assert(slots == 2 || slots == 4);
    static_assert(!planar || slots == 4);
    static constexpr uint32_t bytes = slots * 512;
    using Packet = DensePacket<bytes>;

    static constexpr uint32_t source(uint32_t k, uint32_t u, uint32_t side) {
        return k * (bytes / 2) + (planar ? side * 512 + u * 128 : u * 256 + side * 128);
    }

    template <typename Copy>
    static inline void whole(Copy copy) {
#pragma GCC unroll 16
        for (uint32_t i = 0; i < slots * 4; ++i) {
            const uint32_t k = i / slots, u = i % slots;
            if (k == 3 && u == 1)
                continue;
            const uint32_t t = 6 * u;
#pragma GCC unroll 2
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t face = (t / 16) * 1024 + side * 512 + t % 16 * 32;
                copy(source(k, u, side), k == 3 ? Packet::fourth(face) : k * bytes + face);
            }
        }
    }

    template <typename Copy>
    static inline void split(Copy copy) {
#pragma GCC unroll 2
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t src = source(3, 1, side);
            copy(src, Packet::fourth(side * 512 + 192));
            copy(src + 64, Packet::fourth(side * 512 + 256));
        }
    }
};

constexpr uint32_t kv_vector(uint32_t bands, uint32_t p) {
    if (p < 96)
        return p;
    const uint32_t offset = (p - 96) * 64;
    if (bands == 6)
        return DensePacket<2048>::fourth(offset) / 64;
    // Each 16x32 source expands into the upper half of its OWN FP32
    // DST tile. Its successor starts at vector 32 even on the short graph.
    const uint32_t src = DensePacket<1024>::fourth(offset) / 64;
    return (src / 16) * 32 + src % 16;
}
}  // namespace engram
