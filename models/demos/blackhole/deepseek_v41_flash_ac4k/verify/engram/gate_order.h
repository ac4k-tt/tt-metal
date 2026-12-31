// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace engram {
// Flags are monotonic for the lifetime of a Program. The two halves
// of a B16 gate are independent, and both must be present for this
// stream. Never pair halves from different streams.
template <bool twin, typename Read>
inline bool gate_ready(uint32_t stream, Read flag) {
    if (!flag(1 + stream))
        return false;
    if constexpr (twin)
        return flag(1 + (stream ^ 2)) != 0;
    return true;
}

template <bool twin, typename Read>
inline uint32_t first_gate(uint32_t first, Read flag) {
    return gate_ready<twin>(first, flag) ? 0u : gate_ready<twin>(first + 1, flag) ? 1u : 2u;
}
}  // namespace engram
