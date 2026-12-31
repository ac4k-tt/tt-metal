// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "presort_page.h"
#include "score_rebuild.h"
#include "score_layout.h"
#include "api/compute/reconfig_data_format.h"
#include "sort_stream.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Separate scores exactly as in the reference. The integer swap operand
// is opaque to comparisons. Retain the 11-bit LLK coordinate during
// the rebuilds and decode only the 512 entries that survive the row.
template <int offset>
inline void separate_faces() {
    for (uint32_t i = 0; i < 16; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
        TTI_SFPOR(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, offset);
    }
}
inline void split_coordinates() { separate_faces<64>(); }

#if defined(LOCAL_PRESORT)
inline void split_page(uint32_t base) {
    _sfpu_load_imm32_(p_sfpu::LREG0, base);
    TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);
    split_coordinates();
}
#endif

inline void decode_coordinates() {
    for (uint32_t i = 0; i < 16; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG4, 0);
        TTI_SFPSHFT((-2) & 0xfff, p_sfpu::LREG4, p_sfpu::LREG4, 1);
        _topk_xl_decode_row_major_index_<512>();
        TTI_SFPOR(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif

// Reuse projection workers only after Q is published. Preserve the exact
// local permutation: the first 512 elements descend, subsequent chunks
// ascend. Classic ranks split a zero-stamped chunk on the receiving core.
inline void prepare_sorted_chunks() {
    cb_wait_front(24, 1);
    const uint32_t n = ckernel::read_tile_value(24, 0, 0);
    if (!n)
        return;
    const uint32_t header = ckernel::read_tile_value(24, 0, 1);
    const uint32_t tail = indexer::page_tail(header);
    CircularBuffer raw(25);
    pack_reconfig_data_format(26);
    const uint32_t origin = ckernel::read_tile_value(24, 0, 2), stride = ckernel::read_tile_value(24, 0, 3);
    for (uint32_t i = origin; i < n; i += stride) {
        tile_regs_acquire();
        load_presort_page<512>(raw, i + 1 == n ? tail : 512, i == origin);
        presort_loaded_page<512>((header & indexer::separate_tags) ? 0 : i, i != 0);
        tile_regs_commit();
        cb_reserve_back(26, 1);
        tile_regs_wait();
        // Raw UINT32 tiles keep the low stamp, including subnormal bit
        // patterns that would be lost in a floating-point conversion.
        pack_tile(0, 26);
        tile_regs_release();
        cb_push_back(26, 1);
    }
}

#ifdef LOCAL_PRESORT
// A short row is already in this worker's CB8. Keep the page and the
// survivor side by side, without sending either through the sort FIFO.
template <bool classic>
inline void sort_here(
    CircularBuffer& input, uint32_t slot, uint32_t page, bool last, volatile tt_l1_ptr uint32_t* header) {
    copy_score_page<512>(input, slot, last ? indexer::page_tail(header[1]) : 512);
    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices_rt<512>(slot, classic ? 0 : page);
    topk_xl_init<512, true>();
    topk_xl_local_sort<512>(slot, page != 0);
    if constexpr (classic) {
        topk_xl_separate_indices_row_major_reinit();
        MATH((
            _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::split_page, slot, VectorMode::RC_custom, page * 2048)));
    }
}
#endif

template <bool classic, bool local = false>
inline void reduce_presorted(uint32_t chunks) {
#ifdef SLOT_PAGES
    const uint32_t total = ckernel::read_tile_value(9, 0, 13);
#else
    const uint32_t total = chunks;
#endif
    if constexpr (classic && !local)
        topk_xl_separate_indices_row_major_init_static<0, 0>();
#ifdef LOCAL_PRESORT
    CircularBuffer raw(8);
    volatile tt_l1_ptr uint32_t* header = nullptr;
    if constexpr (local) {
        header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ckernel::get_tile_address(9, 0));
        reconfig_data_format_srca(25, 8);
    }
#endif
    for (uint32_t i = 0; i < chunks; ++i) {
        const uint32_t slot = i ? (classic ? 2 : 1) : 0;
#ifdef LOCAL_PRESORT
        if constexpr (local) {
            sort_here<classic>(raw, slot, i, i + 1 == chunks, header);
        } else
#endif
        {
            cb_wait_front(25, 1);
            prepare_page_copy<classic, 25>(i);
            copy_tile(25, 0, slot);
            cb_pop_front(25, 1);
            if constexpr (classic) {
                topk_xl_separate_indices_row_major_reinit();
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::split_coordinates, slot, VectorMode::RC_custom)));
                // Each chunk uses an 11-bit coordinate. The page number
                // therefore advances in units of 2048 while still encoded.
                topk_xl_separate_indices_row_major_advance_chunk_base<2048>();
            }
        }
        if (i != 0 || total == 1) {
            if constexpr (local)
                topk_xl_init<512, !classic>();
            else
                prepare_page_merge<classic, 512>(i);
            if (i)
                topk_xl_merge<512, !classic>(0);
            rebuild_local_scores<classic>();
        }
    }
#ifdef LOCAL_PRESORT
    if constexpr (local) {
        reconfig_data_format_srca(8, 25);
    }
#endif
#ifdef SLOT_PAGES
    // All-survivor pages cannot lose to the neutral sentinel. Rebuild is
    // still a permutation of equal scores, so issue it once per missing
    // page with the same tagged survivors in DST.
    // No copy, merge or format change runs between these rebuilds.
    if (chunks < total) {
        topk_xl_init<512, !classic>();
        for (uint32_t i = chunks; i < total; ++i) rebuild_local_scores<classic>();
    }
#endif
    if constexpr (classic) {
        topk_xl_separate_indices_row_major_init_static<7, 0xf800>();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::decode_coordinates, 1, VectorMode::RC_custom)));
    } else {
        topk_xl_separate_indices_row_major_global_init();
        topk_xl_separate_indices_row_major_global<512>(0);
    }
}
