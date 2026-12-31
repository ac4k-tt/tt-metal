// SPDX-License-Identifier: Apache-2.0
#pragma once

// The large-TopK survivor is still in DST. Apply e = 8*slot + c before
// the value and index faces are transposed. The ordering is unchanged.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void address_from_slot(uint32_t rank) {
    TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, rank & 7u);
    for (uint32_t i = 0; i < 16; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSHFT(3, p_sfpu::LREG0, p_sfpu::LREG0, 1);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 0);
    }
}

// A numerical FP32->BF16 pack canonicalizes negative zero. Shift the
// unchanged high bits and move them to the UInt16 packer's input half.
inline void preserve_bf16_payload() {
    for (uint32_t i = 0; i < 16; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSHFT((-16) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, 1);
        TTI_SFPSTORE(p_sfpu::LREG0, 9, ADDR_MOD_0, 0);
    }
}

inline void preserve_slots() {
    for (uint32_t i = 0; i < 16; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, 9, ADDR_MOD_0, 0);
    }
}

inline void remove_sort_exponent() {
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, 0x000f);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0xffff);
    for (uint32_t i = 0; i < 16; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif

inline void global_ids(uint32_t rank) {
    MATH((ckernel::sfpu::_topk_large_indices_mark_neginf_indices_init_()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::address_from_slot, 1, VectorMode::RC_custom, rank)));
}

inline void strip_encoding() {
    MATH((ckernel::sfpu::_topk_large_indices_mark_neginf_indices_init_()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::remove_sort_exponent, 0, VectorMode::RC_custom)));
}

inline void order_score_words() {
    transpose_dest<true, false>(0);
    MATH((ckernel::sfpu::_topk_large_indices_mark_neginf_indices_init_()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::preserve_bf16_payload, 0, VectorMode::RC_custom)));
}

inline void pack_score_words(bool narrow) {
    // TopK split already cleared the low 16 bits of the FP32 values.
    // "bf16" uses UInt16 to pack the raw BF16 bits. "words" retains the
    // unmodified UINT32 words so a RISC can extract their high halves.
    pack_untilize_uninit(17);
    pack_untilize_dest_init<1, 1>(22);
    cb_reserve_back(22, 1);
    pack_untilize_dest<1, 1>(22, 1, 0, 0);
    cb_push_back(22, 1);
    if (narrow) {
        cb_reserve_back(27, 1);
        pack_untilize_dest<1, 1>(27, 1, 0, 1);
        cb_push_back(27, 1);
    }
    pack_untilize_uninit(22);
    pack_untilize_dest_init<1, 1>(17);
}

// Consume the K=512 survivor without a second L1 gather. A compact packet
// keeps the comparison order and uses the source rank as the low three
// address bits. Above 524288 entries all ranks send full 20-bit IDs.
inline void emit_candidates() {
    const bool narrow = ckernel::read_tile_value(9, 0, 8) != 0;
    if (!narrow)
        global_ids(ckernel::read_tile_value(9, 0, 2));
    topk_large_indices_mark_neginf_indices_init();
    topk_large_indices_mark_neginf_indices<512>(0);
    // A 512-entry survivor has one index tile immediately after its values.
    transpose_dest_init<true, false>(17);
    transpose_dest<true, false>(1);
    order_score_words();
    if (narrow) {
        MATH((ckernel::sfpu::_topk_large_indices_mark_neginf_indices_init_()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::preserve_slots, 1, VectorMode::RC_custom)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_score_words(narrow);
    if (!narrow) {
        cb_reserve_back(17, 1);
        pack_untilize_dest<1, 1>(17, 1, 0, 1);
        cb_push_back(17, 1);
    }
    tile_regs_release();
}

template <uint32_t source>
inline void publish_candidates() {
    emit_candidates();
}
