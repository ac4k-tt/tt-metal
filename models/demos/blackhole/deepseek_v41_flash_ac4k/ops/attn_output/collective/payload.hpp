// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace tp8 {
// A physical band contains eight rows of 64 BF16 values. We can omit
// the final band, or the four padding rows in the second B8 band.
template <uint32_t full>
constexpr uint32_t live_bytes(uint32_t bands) {
    static_assert(full == 2048 || full == 3072);
    return bands & (1u << (full / 1024 - 1)) ? full : full - 1024;
}

// The first DMA includes all of band zero plus the four valid rows
// of the next face. Each subsequent DMA drops four padding rows.
// All four writes share the existing fence before the ready signal.
template <typename Write>
inline void write_partial(uint32_t live, Write write) {
    write(0, 0, live);
}

// Both transmit buffers keep each pair at its original base. The second
// producer places its data immediately after the shortened first half.
constexpr uint32_t paired_address(uint32_t address, uint32_t half, uint32_t full, uint32_t live) {
    return address - (half & 1u) * (full - live);
}

// Reserve the maximum 2D header even for small control masks. Only the
// actual header and live bytes are sent. The next pair never moves.
constexpr uint32_t header_reserve = 128;
constexpr uint32_t framed_offset(uint32_t index, uint32_t full) {
    return index * (header_reserve + 2 * full) + header_reserve;
}

constexpr uint32_t return_address(uint32_t base, uint32_t k, uint32_t full, uint32_t live) {
    return paired_address(base + k * full, k, full, live);
}

// With input pairs, bit 4 * position + peer in the sender readiness word
// identifies the block. The local reducer always uses bit 0 and a fixed slot.
constexpr uint32_t partial_address(uint32_t address, uint32_t ready_bit, uint32_t full, uint32_t live) {
    return paired_address(address, ready_bit >> 2, full, live);
}

}  // namespace tp8
