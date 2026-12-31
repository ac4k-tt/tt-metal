// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block_control.h"

namespace indexer {
// At most four distinct headers and payloads may be in flight. Never
// block for a new page while holding the only reusable FIFO credit.
template <uint32_t limit, typename Progress, typename Forward, typename Retire>
inline void consume_block_pages(uint32_t total, Progress progress, Forward forward, Retire retire) {
    constexpr uint32_t cb = 23, depth = kStreamDepth;
    static_assert(limit == 1 || limit == 2 || limit == 4);
    uint32_t held = 0;
    for (uint32_t i = 0; i < total; ++i) {
        if (!held)
            progress(i);
        cb_wait_front(cb, held + 1);
        const uint32_t payload = get_read_ptr(cb) + held * kStreamStride + kBlockPrefix;
        auto* meta = reinterpret_cast<BlockMeta>(payload + kChunkBytes);
        forward(payload, meta[0], meta[1], meta[2], i);
        ++held;
        // At a physical ring boundary release exactly to the end of
        // the CB. Never batch across the wrap or the final short page.
        if (held == limit || (i + 1) % depth == 0 || i + 1 == total || !cb_pages_available_at_front(cb, held + 1)) {
            retire(held);
            cb_pop_front(cb, held);
            held = 0;
        }
    }
}
}  // namespace indexer
