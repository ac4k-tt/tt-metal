// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace indexer {
// Eight banks each hold five consecutive tiles per reader. A full
// panel pulls 40 tiles in eight packets. Split just the first panel
// when the first 16 terms should be available as early as possible.
template <bool early>
struct GateStripe {
    static constexpr uint32_t panels = early ? 5 : 4;
    uint32_t group, offset, count;
    constexpr explicit GateStripe(uint32_t panel) :
        group(early && panel ? panel - 1 : panel),
        offset(early && panel == 1 ? 2 : 0),
        count(early && panel < 2 ? 2 + panel : 5) {}

    constexpr uint32_t begin() const { return 40 * group + 8 * offset; }
    constexpr uint32_t worker(uint32_t bank) const { return group * 8 + bank; }
    constexpr uint32_t tile(uint32_t bank, uint32_t lane = 0) const { return begin() + bank * count + lane; }
};
}  // namespace indexer
