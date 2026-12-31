// SPDX-License-Identifier: Apache-2.0
#pragma once

template <bool refresh, bool need_local = false, bool borrow = false>
inline uint32_t publish_band_mask() {
    static_assert(!borrow || need_local);
    cb_reserve_back(17, 1);
    uint32_t mask = ~0u;
    auto* shard = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(17));
    if constexpr (refresh) {
        // Integrated execution. One contribution, even for an idle group.
        const auto* message = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
        uint32_t code;
        do {
            invalidate_l1_cache();
            code = *message;
        } while (!code);
        mask = code - 1;
        // UNPACK consumes only the first word. Retain the separate dense
        // mask in the same 32-byte shard across the remaining layers.
        shard[0] = mask & 255;
        if constexpr (borrow)
            shard[1] = mask >> 8;
    } else if constexpr (need_local) {
        mask = shard[0];
        if constexpr (borrow)
            mask |= shard[1] << 8;
    }
    // A steady-state Program can reuse the first Program's mask. An
    // isolated replay reuses the mask set by the untimed U producer.
    cb_push_back(17, 1);
    return mask;
}
