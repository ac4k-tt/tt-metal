// SPDX-License-Identifier: Apache-2.0
#pragma once

// Only the classic (separate tag) 512-way merge after split_coordinates
// satisfies this invariant. Its first two faces contain BF16 scores in
// the high word with 16 zero low bits. TRNSPSRCB + MOVB2D in TF32 mode
// moves the entire score, including signed zero. There is no low half
// to save via SrcA. The optional 19-bit tag representation fits the
// same path without converting its payload to a floating-point value.
#if defined(BF16_REBUILD) && defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
#ifdef TRISC_MATH
#include "column_step.h"
namespace ckernel::sfpu {
template <int offset>
inline void transpose_upper_19() {
#pragma GCC unroll 4
    for (int r = 0; r < 16; r += 4) TTI_MOVD2B(0, 16 + r, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, offset + r);
    TTI_TRNSPSRCB;
#pragma GCC unroll 4
    for (int r = 0; r < 16; r += 4) TTI_MOVB2D(0, 16 + r, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, offset + r);
}
inline void transpose_scored_pair() {
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));
    transpose_upper_19<0>();
    transpose_upper_19<16>();
    transpose_dest_face_32b<64>();
    transpose_dest_face_32b<80>();
}

inline void replay_score_columns() {
    lltt::replay(0, column_slots);
    lltt::replay(0, column_slots);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
inline void score_columns() {
    load_replay_buf<Exec>(0, column_slots, [] {
        load8_rows_x2_unfused<64, 8>();
        bitonic_sort_len_16_alt<false>(false);
        store8_rows_x2_unfused<64, 8, 16>();
    });
    lltt::replay(0, column_slots);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
template <bool resident = false>
inline void rebuild_bf16_scores() {
    enter_transpose_cfg_block();
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    transpose_scored_pair();
    score_columns();
    set_dst_write_addr_offset(2);
    replay_score_columns();
    set_dst_write_addr_offset(0);
    transpose_scored_pair();
    leave_transpose_cfg_block();

#if TOPK_XL_UNFUSED_MACRO
    if constexpr (!resident)
        topk_xl_unfused_macro::program_templates<false>();
#endif
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
#if TOPK_XL_UNFUSED_MACRO
        topk_xl_unfused_macro::record_ce_full<64, 16, 8>(false);
        lltt::replay(0, 15);
        topk_xl_unfused_macro::ce_tail<64, 16, 24>();
#else
        load8_rows_x2_unfused<64, 16>();
        bitonic_sort_len_k<false>(false);
        store8_rows_x2_unfused<64, 16, 8>();
        load8_rows_x2_unfused<64, 16>();
        bitonic_sort_len_k<false>(false);
        store8_rows_x2_unfused<64, 16, 24>();
#endif
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        score_columns();
        set_dst_write_addr_offset(i ? 0 : 2);
    }
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}
}  // namespace ckernel::sfpu
#endif
#endif

template <bool classic>
inline void rebuild_local_scores() {
#if defined(BF16_REBUILD) && defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
    if constexpr (classic) {
        UNPACK((llk_unpack_set_srcb_dummy_valid()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rebuild_bf16_scores<>, 0, VectorMode::RC_custom)));
        return;
    }
#endif
    topk_xl_rebuild<512, !classic>(0, false);
}
