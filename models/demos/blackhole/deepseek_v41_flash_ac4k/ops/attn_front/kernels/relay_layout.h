// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// A full physical BF16 tile occupies eight 256 B strips. With the final
// strip masked at output, the next tile can start in that strip. Leave a
// guard at every five-tile and 32-tile boundary so UNPACK never touches
// data still in flight from another sender or from a later publication.
// The two types of boundary coincide only at the end (tile 160).
constexpr uint32_t grouped_h_strip(uint32_t tile) { return tile * 7 + tile / 5 + tile / 32; }

constexpr bool grouped_h_guard(uint32_t tile) { return (tile + 1) % 5 == 0 || (tile + 1) % 32 == 0; }

constexpr bool grouped_h = false;
constexpr bool dense_h = false;

// The six-strip view has no holes. UNPACK consumes exactly these six
// strips, so the next publication needs no trailing guard.
constexpr uint32_t relay_strip(uint32_t tile) { return dense_h ? tile * 6 : grouped_h_strip(tile); }

constexpr uint32_t h_piece_offset(uint32_t offset, bool dense) { return dense && offset == 1536 ? 1280 : offset; }

constexpr uint32_t relay_offset(uint32_t tile, uint32_t bytes) {
    return grouped_h && bytes == 2048 ? 256 * relay_strip(tile) : tile * bytes;
}
