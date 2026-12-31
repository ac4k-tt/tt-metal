// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/matmul.h"

#if (defined(PROJECTION_RELEASE) || defined(QK_RELEASE)) && defined(TRISC_MATH) && defined(ARCH_BLACKHOLE) && \
    !defined(LLK_SAN_ENABLE) && MM_THROTTLE == 0
#define INDEXER_RELEASE_LAST
#endif

#ifdef PROJECTION_ROWS
#include "projection_rows.h"
#endif

// The regular initializer records one complete fidelity phase at
// math::replay_buf_offset for both geometries. The last MVMUL can reset
// fidelity, reset all counters and release the consumed source banks.
inline void release_modifier_init() {
#ifdef INDEXER_RELEASE_LAST
    static_assert(MATH_FIDELITY == MathFidelity::HiFi4);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
#endif
}

// A local instance belongs to one invocation. MATH may retain both
// phase bodies until a throttle request returns ownership to the LLK.
// Only the QK product transposes its right operand. WiQ and the
// projection of h use a full tile without transposition. They all reuse
// SrcB for a single row of output tiles. The final score reduction uses
// an 8-row left operand with a four-instruction phase.
struct ProductPhases {
#if defined(INDEXER_RELEASE_LAST) && defined(RESIDENT_SCORE)
    bool resident = true;

#ifdef ADVANCE_DST
    // Keep Dst_Cr at the first row of the current tile. Each phase
    // returns to this row. Only the last multiply of a column advances
    // Dst_Cr, and only the last column clears it. Modifier 7 stays zero
    // for SFPU accesses after the final gate product.
    static constexpr uint32_t short_step = ADDR_MOD_0;
    static constexpr uint32_t last_column = ADDR_MOD_3;
    inline void record_columns() {
        addr_mod_t{
            .srca = {.clr = 1, .cr = 1},
            .srcb = {.clr = 1, .cr = 1},
            .dest = {.clr = 1, .cr = 1},
            .fidelity = {.clr = 1},
        }
            .set(last_column);
        addr_mod_t{
            .srca = {.clr = 1, .cr = 1},
            .srcb = {.clr = 1, .cr = 1},
            .dest = {.cr = 1},
            .fidelity = {.incr = 1},
        }
            .set(ADDR_MOD_5);
        addr_mod_t{
            .srca = {.clr = 1, .cr = 1},
            .srcb = {.clr = 1, .cr = 1},
            .dest = {.incr = 64, .cr = 1},
            .fidelity = {.clr = 1},
        }
            .set(ADDR_MOD_6);
    }
#else
    static constexpr uint32_t short_step = ADDR_MOD_3;
    static constexpr uint32_t last_column = ADDR_MOD_6;
#endif

    // Slots 16..31 contain one full QK fidelity phase from the initial
    // matmul_block_init. The optional filter uses no replay instructions.
    // The 32x32 product uses modifiers 0,1,2,4,5,6. While slot 3
    // holds the last-column reset the gate borrows slot 0.
    inline void record_gate() {
        static_assert(ckernel::math::replay_buf_offset == 16);
#ifdef ADVANCE_DST
        record_columns();
#else
        addr_mod_t{
            .srca = {.incr = 16, .clr = 0, .cr = 0},
            .srcb = {.incr = 0, .clr = 0, .cr = 0},
            .dest = {.incr = 16, .clr = 0, .cr = 0},
        }
            .set(short_step);
#endif
        load_replay_buf(0, 16, [] {
#pragma GCC unroll 4
            for (uint32_t phase = 0; phase < 4; ++phase) {
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, short_step, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, short_step, 0);
                if (phase == 3) {
                    TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0);
                } else {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
                }
            }
        });
    }

    template <bool full>
    inline void switch_math(uint32_t left, uint32_t right) {
        state_configure(right, left, __builtin_LINE());
        // Match matmul_configure_addrmod for the transposed full
        // product and the two-face, eight-row reduction respectively.
        if constexpr (full) {
#ifdef ADVANCE_DST
            addr_mod_t{
                .srca = {.incr = 0},
                .srcb = {.incr = 8},
                .dest = {.incr = 8},
            }
                .set(ADDR_MOD_0);
#endif
            addr_mod_t{
                .srca = {.incr = 16, .clr = 0, .cr = 1},
                .srcb = {.incr = 48, .clr = 0, .cr = 1},
                .dest = {.incr = 0, .clr = 0, .cr = 1},
            }
                .set(ADDR_MOD_4);
        } else {
#ifdef ADVANCE_DST
            addr_mod_t{
                .srca = {.incr = 16},
                .srcb = {.incr = 0},
                .dest = {.incr = 16},
            }
                .set(short_step);
#endif
            addr_mod_t{
                .srca = {.incr = 16, .clr = 0, .cr = 0},
                .srcb = {.incr = 16, .clr = 0, .cr = 0},
#ifdef ADVANCE_DST
                .dest = {.cr = 1},
#else
                .dest = {.incr = 0, .clr = 1, .cr = 0},
#endif
            }
                .set(ADDR_MOD_4);
        }
        math::reset_counters(p_setrwc::SET_ABD_F);
        math::_configure_default_zero_flag_state_();
    }
#endif

    template <bool full, uint32_t group, bool transpose = full>
    inline void init(uint32_t left, uint32_t right, uint32_t kt, bool first = false) {
#if defined(INDEXER_RELEASE_LAST) && defined(RESIDENT_SCORE)
        static_assert(full == transpose);
        if (resident && !first) {
            switch_math<full>(left, right);
            return;
        }
#endif
        matmul_block_init(left, right, transpose, group, 1, kt);
        release_modifier_init();
#if defined(PROJECTION_ROWS) && defined(TRISC_MATH)
        static_assert(full && !transpose);
        indexer::record_projection();
#endif
#if defined(INDEXER_RELEASE_LAST) && defined(RESIDENT_SCORE)
        if (first) {
#ifdef QK_RELEASE
            // The standalone QK worker never switches to the gate.
            // Its only retained state is the set of column modifiers.
            record_columns();
#else
            record_gate();
#endif
        }
#endif
    }

    template <bool full, uint32_t group, bool transpose = full>
    inline void product(
        uint32_t left,
        uint32_t right,
        uint32_t left_index,
        uint32_t right_index,
        uint32_t kt,
        uint32_t columns = group) {
#if defined(PROJECTION_ROWS) && defined(TRISC_MATH)
        static_assert(full && !transpose);
        state_configure(right, left, __builtin_LINE());
        indexer::project_columns(columns);
        return;
#endif
        // The MOP is unchanged for 1 <= ct <= group and rt = 1.
        // The last active column releases SrcB in every throttle mode.
#ifdef INDEXER_SHORT_MATH
        if constexpr (!full) {
            state_configure(right, left, __builtin_LINE());
#if defined(INDEXER_RELEASE_LAST) && defined(RESIDENT_SCORE)
            // A request can arrive during the short product, before
            // the next full product hands the MOP back to the LLK.
            if (resident ? issue_throttled_gate<group, short_step>(columns) : issue_throttled_gate<group>(columns))
#else
            if (issue_throttled_gate<group>(columns))
#endif
                return;
#ifndef INDEXER_RELEASE_LAST
            llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, columns, 1);
            return;
#endif
        }
#endif
#ifdef INDEXER_RELEASE_LAST
        static_assert(MATH_FIDELITY == MathFidelity::HiFi4);
        // Check the same FW request as matmul_block on every full block. Delegate
        // both a throttle request and the transition back to the library. The
        // replay slot then always holds the right geometry for the next block.
        if (!full || (!ckernel::throttled_mop_status && !(*ckernel::throttle_ptr & 1u))) {
            if constexpr (full)
                state_configure(right, left, __builtin_LINE());
            constexpr uint32_t phase = full ? 16 : 4;
            constexpr uint32_t base = ckernel::math::replay_buf_offset;
#pragma GCC unroll 4
            for (uint32_t j = 0; j < columns; ++j) {
#if defined(ADVANCE_DST) && defined(RESIDENT_SCORE)
                // The LLK and the throttled gate may both leave the
                // offset pointing to a nonzero column. Rebase even then.
                if (!resident || !j)
#endif
                    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(j);
#ifdef RESIDENT_SCORE
                if constexpr (!full) {
                    if (resident) {
                        if (j + 1 == columns) {
                            lltt::replay(0, 15);
                            TTI_MVMUL(p_setrwc::CLR_AB, 0, last_column, 0);
                        } else {
                            lltt::replay(0, 16);
                        }
                        continue;
                    }
                }
#endif
                {
                    lltt::replay(base, phase);
                    lltt::replay(base, phase);
                    lltt::replay(base, phase);
                }
                lltt::replay(base, phase - 1);
                if (j + 1 == columns) {
#if defined(ADVANCE_DST) && defined(RESIDENT_SCORE)
                    if (resident) {
                        TTI_MVMUL(p_setrwc::CLR_AB, 0, last_column, 0);
                    } else
#endif
                    {
                        TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0);
                    }
                } else {
                    TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0);
                }
            }
            return;
        }
#ifdef RESIDENT_SCORE
        if (resident) {
            // The FW flag can change again by the time the LLK samples it.
            // Rebuild a valid unthrottled MOP for this shape in either case.
            resident = false;
            matmul_block_init(left, right, transpose, group, 1, kt);
        }
#endif
#endif
        matmul_block(left, right, left_index, right_index, 0, transpose, columns, 1, kt);
#ifdef INDEXER_RELEASE_LAST
        if (!ckernel::throttled_mop_status)
            release_modifier_init();
#endif
    }
};
