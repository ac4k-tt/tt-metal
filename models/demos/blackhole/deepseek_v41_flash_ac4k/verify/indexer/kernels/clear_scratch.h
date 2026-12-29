// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/fill.h"

// Use only before initialising the first product or after the last
// sort. Both modifier 6 and replay entries 0..15 are dead at these
// boundaries. An SFPU store addresses 32 FP32 lanes in four rows.
// Advancing by two toggles the column parity, then advances four rows.
#if defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <uint32_t slots>
inline void zero_raw_slots() {
    constexpr uint32_t zero = 9;  // Read-only LReg[9] is all zero bits.
    addr_mod_t{.dest = {.incr = 2}}.set(ADDR_MOD_6);
    load_replay_buf<Exec>(0, 16, [] {
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 16; ++i) TTI_SFPSTORE(zero, InstrModLoadStore::INT32, ADDR_MOD_6, 0);
    });
#pragma GCC unroll 4
    for (uint32_t i = 1; i < slots * 2; ++i) lltt::replay(0, 16);
}
}  // namespace ckernel::sfpu
#endif
#endif

template <uint32_t slots>
inline void fill_zeros() {
    fill_tile_init();
#if defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
    if constexpr (slots > 1) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::zero_raw_slots<slots>, 0, VectorMode::RC_custom)));
        return;
    }
#endif
    for (uint32_t i = 0; i < slots; ++i) fill_tile(i, 0.0f);
}

// A following kernel can use exactly these DST slots for FP32 accumulation.
// Packed [score, stamp] and integer index words must leave neither live
// flags nor raw bits in the physical accumulators. Clear after the last
// consumer's tile_regs_release, including when switching roles in a trace.
template <uint32_t slots>
inline void clear_sort_scratch() {
    tile_regs_acquire();
    fill_zeros<slots>();
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}

// The preceding program can be an unrelated operator, including a native
// TopK on this worker. Clean both banks of a half-synchronised destination
// before the first matrix multiply. Operand reads proceed concurrently.
template <uint32_t slots>
inline void clear_accumulators() {
    clear_sort_scratch<slots>();
    clear_sort_scratch<slots>();
}
