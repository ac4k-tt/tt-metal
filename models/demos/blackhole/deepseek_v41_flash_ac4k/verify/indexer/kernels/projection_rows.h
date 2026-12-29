// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/matmul.h"

// Full input tiles and DST pitch. The first 12/24 rows contain all
// reserved slots, including gaps. Drop only whole unused 8-row bands.
// For every retained row, preserve both K faces in each HiFi4 phase.
#if defined(PROJECTION_ROWS) && defined(TRISC_MATH)
#ifndef INDEXER_RELEASE_LAST
#error "Partial projection needs Blackhole HiFi4 with projection release enabled"
#endif
namespace indexer {
static_assert(PROJECTION_ROWS == 16 || PROJECTION_ROWS == 24);
static_assert(MATH_FIDELITY == MathFidelity::HiFi4 && MM_THROTTLE_MAX == 5);
constexpr uint32_t projection_phase_size = PROJECTION_ROWS / 2;
constexpr uint32_t projection_base = ckernel::math::replay_buf_offset;

template <bool spaced, uint32_t modifier, uint32_t clear = p_setrwc::CLR_NONE>
inline __attribute__((always_inline)) void project_step() {
    if constexpr (spaced) {
        TTI_NOP;
        TTI_NOP;
    }
    TTI_MVMUL(clear, 0, modifier, 0);
}

template <bool spaced, uint32_t clear = p_setrwc::CLR_NONE>
inline __attribute__((always_inline)) void project_phase() {
    // A is the weight and B the activation. Visit rows 0..15
    // of both output faces, then rows 16..23 if present.
    project_step<spaced, ADDR_MOD_0>();
    project_step<spaced, ADDR_MOD_1>();
    project_step<spaced, ADDR_MOD_0>();
    if constexpr (PROJECTION_ROWS == 24) {
        project_step<spaced, ADDR_MOD_2>();
        project_step<spaced, ADDR_MOD_3>();
        project_step<spaced, ADDR_MOD_4>();
    } else {
        project_step<spaced, ADDR_MOD_3>();
    }
    // Return to the same output rows for the second half of K.
    project_step<spaced, ADDR_MOD_0>();
    project_step<spaced, ADDR_MOD_1>();
    project_step<spaced, ADDR_MOD_0>();
    if constexpr (PROJECTION_ROWS == 24) {
        project_step<spaced, ADDR_MOD_2>();
        project_step<spaced, ADDR_MOD_3>();
    }
    if constexpr (clear == p_setrwc::CLR_NONE) {
        project_step<spaced, ADDR_MOD_5>();
    } else {
        project_step<spaced, ADDR_MOD_6, clear>();
    }
}

inline void record_projection() {
    if constexpr (PROJECTION_ROWS == 16) {
        // No lower faces. From A1/B0+8 to A2/B1, return DST to zero.
        addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}}.set(ADDR_MOD_3);
    } else {
        // No rows 24..31. Advance to the right face at the same B row.
        addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_3);
    }
    load_replay_buf(projection_base, projection_phase_size, [] { project_phase<false>(); });
}

inline void project_columns(uint32_t columns) {
    // Observe the FW request once per block as in the regular LLK.
    // The throttled branch preserves level-5 spacing on every multiply
    // without touching a replay slot that a later block will need.
    const bool spaced = (*ckernel::throttle_ptr & 1u) != 0;
    for (uint32_t j = 0; j < columns; ++j) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(j);
        if (spaced) {
            for (uint32_t phase = 0; phase < 3; ++phase) project_phase<true>();
            if (j + 1 == columns) {
                project_phase<true, p_setrwc::CLR_AB>();
            } else {
                project_phase<true, p_setrwc::CLR_A>();
            }
        } else {
            lltt::replay(projection_base, projection_phase_size);
            lltt::replay(projection_base, projection_phase_size);
            lltt::replay(projection_base, projection_phase_size);
            lltt::replay(projection_base, projection_phase_size - 1);
            if (j + 1 == columns) {
                TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0);
            } else {
                TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0);
            }
        }
    }
}
}  // namespace indexer
#endif
