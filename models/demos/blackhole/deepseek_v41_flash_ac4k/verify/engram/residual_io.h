// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace engram {

// Both DMs read immutable CB5 until their write barriers complete.
// Use CB5 publication order even if the odd gate is ready first.
// YLAST moves one tile of the second result. YPEER does so for both.
// YBRISC keeps the two-DM handshake with only one issuing NoC.
constexpr bool peer_store([[maybe_unused]] uint32_t item, [[maybe_unused]] uint32_t j, [[maybe_unused]] uint32_t lane) {
    return j & 1;
}

// Each stream places four complete tiles in CB5. Vary the stream and the gate row
// so adjacent rows on a common NoC column do not repeat the same bank
// pair throughout the write. The logical Y address never changes.
constexpr uint32_t store_tile(uint32_t lane, [[maybe_unused]] uint32_t h, uint32_t j) { return (lane / 2 + j) % 4; }

// B8 keeps all twelve slot positions, including invalid ones. The two
// 16-column faces have a 256-byte pad after each set of twelve rows.
template <bool Split, typename Accessor>
inline void write_twelve(uint32_t src, const Accessor& y, uint32_t col) {
    const auto dst = y.get_noc_addr(col);
    if constexpr (Split) {
        noc_async_write<768>(src, dst, 768);
        noc_async_write<768>(src + 1024, dst + 1024, 768);
    } else {
        noc_async_write<1792>(src, dst, 1792);
    }
}

// A 24-row FP32 tile contains four 16x16 faces. Bytes [2560,3072) and
// [3584,4096) are padding in the two lower faces. Both DMs must use the
// same range, including when the next layer owns the output buffer.
template <uint32_t Bytes, typename Accessor>
inline void write_residual(uint32_t src, const Accessor& y, uint32_t col) {
    static_assert(Bytes == 2048 || Bytes == 4096);
#ifdef ENGRAM_TRIM
    if constexpr (Bytes == 4096) {
        noc_async_write<2560>(src, y.get_noc_addr(col), 2560);
        noc_async_write<512>(src + 3072, y.get_noc_addr(col, 3072), 512);
        return;
    }
#endif
    noc_async_write<Bytes>(src, y.get_noc_addr(col), Bytes);
}
}  // namespace engram
