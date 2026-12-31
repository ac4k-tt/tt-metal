// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace engram {
struct Receiver {
    uint32_t header;

    constexpr uint32_t id() const { return header & 127; }
    constexpr uint32_t pair() const { return id() >= 46; }
    constexpr uint32_t remote_count() const { return 2 + pair() - ((header >> 7) & 1); }

    // The producer of a local slot is identified separately by projection.
    constexpr uint32_t command(uint32_t i) const {
        const uint32_t byte = (header >> (8 + 8 * i)) & 255;
        const uint32_t slot = byte & 3;
        const uint32_t block = id() - 6 + 40 * (pair() + slot);
        return block | ((byte >> 2) << 8);
    }

    constexpr uint32_t shift_word(uint32_t stream) const {
        const uint32_t slot = stream - 2 * pair();
        return slot == 0 ? 0 : slot + 1;
    }

    // Only the command-selected link observes these fields. It is safe
    // to duplicate each axis position across its two possible links.
    static constexpr uint32_t expand(uint32_t word, uint32_t block) {
        const uint32_t v = (word >> (16 * (block & 1))) & 65535;
        const uint32_t even = (v & 31) | ((v & (31u << 5)) << 5) | ((v & (31u << 10)) << 10);
        return even | (even << 5) | ((v >> 15) * 0xc0000000u);
    }
};
}  // namespace engram
