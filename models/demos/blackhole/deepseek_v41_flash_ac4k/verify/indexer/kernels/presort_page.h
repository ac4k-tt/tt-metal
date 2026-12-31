// SPDX-License-Identifier: Apache-2.0
#pragma once

// A presorter consumes one fixed BF16 source until it returns. A lane
// can start at any page, including the very last one. No merge or
// rebuild runs on this worker while the producer FIFO is active.
template <uint32_t k>
inline void load_presort_page(CircularBuffer& raw, uint32_t active, bool first) {
    static_assert(k == 512 || k == 2048);
#if defined(REUSE_SORT) && defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
    if (first) {
        // Initialize sorting strides, then leave the copy templates
        // installed in both MOP expanders. These Blackhole local sorts
        // use the replay buffer for comparisons and no merge MOP.
        topk_xl_init<k, true>();
        copy_score_page<k>(raw, 0, active);
        return;
    }
    constexpr uint32_t tiles = (k + 1023) / 1024;
    raw.wait_front(tiles);
#ifdef TRISC_MATH
    math::reset_counters(p_setrwc::SET_ABD_F);
#endif
    topk_xl_copy_tile<k>(raw.get_cb_id(), 0, 0, active);
    raw.pop_front(tiles);
#else
    copy_score_page<k>(raw, 0, active);
#endif
}

template <uint32_t k>
inline void presort_loaded_page(uint32_t stamp, bool ascending) {
    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices_rt<k>(0, stamp);
#if defined(REUSE_SORT) && defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
#ifdef TRISC_MATH
    // Stamping used +4 in modifier 6. The local sort needs +32.
    // Modifiers 1 and 5 are still live. Only stamping uses modifier 4.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 32}}.set(ADDR_MOD_6);
#endif
#else
    topk_xl_init<k, true>();
#endif
    topk_xl_local_sort<k>(0, ascending);
}
