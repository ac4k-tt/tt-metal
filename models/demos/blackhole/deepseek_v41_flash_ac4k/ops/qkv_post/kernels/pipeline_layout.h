// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace qkv_post {
// No activation or write from a different row aliases the inactive
// qr and KV head rows. L0 clears them, even on an empty replay.
// All rows still publish exactly the same dependencies to the relays.
constexpr bool clear_inactive = true;

// Each rank owns eight local heads. In each head seven cores compute
// two tiles apiece, and two independent cores rotate one tile apiece.
struct Strip {
    uint32_t head, tile, count;
    explicit Strip(uint32_t worker) :
        head(1 + (worker >= 64 ? worker - 64 : worker / 8)),
        tile(worker >= 64 ? 15 : 2 * (worker % 8)),
        count(tile >= 14 ? 1 : 2) {}
};

// 5+5 activation steps per stripe, then 5+4+1 on the final stripe.
constexpr uint32_t block_start(uint32_t block) { return block == 8 ? 39 : block * 5; }
constexpr uint32_t block_size(uint32_t block) { return block == 8 ? 1 : (block == 7 ? 4 : 5); }

// Low byte = strip or token row, next byte = role. The upper half
// contains an optional WiQ index or the physical source of RoPE tile 15.
// The scale shard has a spare last word for the local job. No per-launch table copy.

template <uint32_t Index>
inline uint32_t job_arg() {
    return get_arg_val<uint32_t>(Index);
}
}  // namespace qkv_post
