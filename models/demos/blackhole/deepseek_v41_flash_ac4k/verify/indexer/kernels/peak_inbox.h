// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
constexpr uint32_t peak_pages(uint32_t blocks) {
    // The newest block is always kept. Its score need not cross the chip.
    return blocks <= 2048 ? 0 : (blocks - 2) / 2048 + 1;
}

struct PeakInbox {
    uint32_t first;
    static constexpr uint32_t slots(uint32_t stripe) { return stripe / 2048; }
    constexpr PeakInbox(uint32_t pages, uint32_t stripe) : first(pages > slots(stripe) ? pages - slots(stripe) : 0) {}
    constexpr uint32_t offset(uint32_t page, uint32_t rank) const { return ((page - first) * 8 + rank) * 4096; }
};
}  // namespace indexer
