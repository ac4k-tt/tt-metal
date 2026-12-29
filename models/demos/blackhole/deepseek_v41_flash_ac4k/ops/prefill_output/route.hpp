// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace tiled_tp8 {
inline uint32_t axis(uint32_t d) { return d == 0 ? 1u : d == 1 ? 3u : 4u; }
// Slots 0..7 hold the source partitioned by destination XOR. Slots
// 9..15 are final outputs indexed by source XOR. Lanes 16..18 hold
// one intermediate hop each and 19..20 the opposite corner's two hops.
inline uint32_t source(uint32_t d, uint32_t s) {
    switch (s) {
        case 0: return axis(d);
        case 1: return axis(d) ^ axis((d + 1) % 3);
        case 2: return 6;
        case 3: return 16 + (d + 2) % 3;
        case 4: return 19;
        default: return 20;
    }
}
inline uint32_t target(uint32_t d, uint32_t s) {
    switch (s) {
        case 0: return 8 + axis(d);
        case 1: return 16 + d;
        case 2: return 19;
        case 3: return 8 + (axis(d) ^ axis((d + 2) % 3));
        case 4: return 20;
        default: return 8 + 6;
    }
}
inline uint32_t first(uint32_t port, uint32_t s) {
    const auto d = port / 2;
    if (s == 2) {
        return port;
    }
    if (s == 4) {
        return 2 * ((d + 2) % 3) + port % 2;
    }
    if (s == 5) {
        return 2 * ((d + 1) % 3) + port % 2;
    }
    return port % 2;
}
inline uint32_t stride(uint32_t s) { return (s == 2 || s >= 4) ? 6 : 2; }
}  // namespace tiled_tp8
