// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/tile_move_copy.h"

// Only for presorted UInt32 streams. On Blackhole a plain UInt32 copy
// unpacks directly to DST. Its MATH side uses the two handshakes and
// ZEROACC to clear per-face zero flags, never the datacopy MOP.
// Keep the full copy_tile call (including the zero-flag workaround).
template <bool separate, uint32_t input, bool resident = false>
inline void prepare_page_copy(uint32_t page) {
    static_assert(UnpackToDestEn && DST_ACCUM_MODE);
    if (page == 0) {
        copy_init(input);
    }
#ifdef TRISC_MATH
    // After a *separate* score/index rebuild, modifier 3 has increment
    // +40. ZEROACC uses modifier 3 with zero increment. The fused sort
    // does not write this modifier. No merge ran after page 0.
    else if (separate && !resident && page > 1) {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_3);
    }
#endif
}

template <bool separate, uint32_t k>
inline void prepare_page_merge(uint32_t page) {
    if (page > 1) {
#ifdef TRISC_MATH
        if constexpr (separate) {
            addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 40}}.set(ADDR_MOD_3);
        }
#endif
        // K=2048 rebuild reinstalls its merge MOP before returning.
        return;
    }
    topk_xl_init<k, !separate>();
}
