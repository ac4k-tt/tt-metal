// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Logical worker placement within a single Blackhole chip. The physical
// NoC coordinates used for remote access still come from the opened mesh.
namespace engram {
inline uint32_t phrase_role(uint32_t worker) {
#ifdef ENGRAM_E_ROLES
    static constexpr uint8_t roles[80] = {ENGRAM_E_ROLES};
    return roles[worker];
#else
    return worker;
#endif
}

constexpr uint32_t gate_column(uint32_t x, uint32_t y, bool tall) {
    if (tall)
        return 4 * y + (x < 6 ? x - 2 : x - 8 + 40);
    return 8 * y + x - (x < 6 ? 2 : 4);
}

constexpr uint32_t column(uint32_t x, uint32_t y) {
#ifdef ENGRAM_TALLGATE
    const uint32_t lane = gate_column(x, y, true);
    return lane;
#else
    return gate_column(x, y, false);
#endif
}

constexpr uint32_t root(uint32_t x, uint32_t y, bool local = false) {
    if (local)
        return 4 * (y & 1) + 2 * (y >= 8) + (x & 1);
    return 4 * (y >= 8) + 2 * (y & 1) + (x & 1);
}

#ifdef ENGRAM_WORKER_IDS
inline uint32_t projection() {
    // The physical bank assignment varies. The host inverts it once.
    static constexpr uint8_t ids[120] = {ENGRAM_WORKER_IDS};
    return ids[12 * get_absolute_logical_y() + get_absolute_logical_x()];
}
#endif
}  // namespace engram
