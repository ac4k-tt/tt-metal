// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/matmul.h"

#if defined(TRISC_MATH) && defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE) && MM_THROTTLE == 0
#define INDEXER_SHORT_MATH
// The stock Blackhole throttled MOP is defined only for complete tiles.
// For the 8x32 gate, keep its level-5 spacing (two NOPs before *every*
// MVMUL) and use the LLK partial-face increments in each phase.
// A resident product keeps the same +16 step in modifier 3.
// This path never changes replay slots, counters beyond this product, or
// the firmware request. The next block samples the same flag afresh.
template <uint32_t group, uint32_t step = ADDR_MOD_2>
inline bool issue_throttled_gate(uint32_t columns = group) {
    static_assert(MM_THROTTLE_MAX == 5 && MATH_FIDELITY == MathFidelity::HiFi4);
    if (!(*ckernel::throttle_ptr & 1u))
        return false;
    for (uint32_t j = 0; j < columns; ++j) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(j);
        for (uint32_t phase = 0; phase < 4; ++phase) {
            TTI_NOP;
            TTI_NOP;
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, step, 0);
            TTI_NOP;
            TTI_NOP;
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
            TTI_NOP;
            TTI_NOP;
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, step, 0);
            TTI_NOP;
            TTI_NOP;
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
        }
        TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    return true;
}
#endif
