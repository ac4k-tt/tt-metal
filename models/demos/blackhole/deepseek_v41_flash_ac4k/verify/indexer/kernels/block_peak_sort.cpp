// SPDX-License-Identifier: Apache-2.0
#include "topk_rows.h"
#include "clear_scratch.h"
#include "presort_page.h"

// One CB20 page contains eight consecutive pairs of BF16 tiles, in
// source rank order. All eight slots in full FP32 DST are scratch for
// the reduction. Leave the two output tiles in place for the local sort.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
enum class PeakStep { FirstFour, NextPair, Finish };

template <PeakStep step>
inline void reduce_peak() {
    // Compare the right member as VC, as in peak_mm.cpp. This matters
    // for a tie between positive and negative zero.
    constexpr uint32_t length = step == PeakStep::NextPair ? 8 : 16;
    addr_mod_t{.dest = {.incr = 2}}.set(ADDR_MOD_6);
    addr_mod_t{}.set(ADDR_MOD_7);
    load_replay_buf<Exec>(0, length, [] {
        if constexpr (step != PeakStep::NextPair) {
            TTI_SFPLOAD(0, InstrModLoadStore::FP32, ADDR_MOD_7, 0);
            TTI_SFPLOAD(1, InstrModLoadStore::FP32, ADDR_MOD_7, 64);
        }
        TTI_SFPLOAD(2, InstrModLoadStore::FP32, ADDR_MOD_7, 128);
        TTI_SFPLOAD(3, InstrModLoadStore::FP32, ADDR_MOD_7, 192);
        TTI_SFPLOAD(4, InstrModLoadStore::FP32, ADDR_MOD_7, 256);
        TTI_SFPLOAD(5, InstrModLoadStore::FP32, ADDR_MOD_7, 320);
        if constexpr (step != PeakStep::NextPair) {
            TTI_SFPLOAD(6, InstrModLoadStore::FP32, ADDR_MOD_7, 384);
            TTI_SFPLOAD(7, InstrModLoadStore::FP32, ADDR_MOD_7, 448);
            if constexpr (step == PeakStep::FirstFour) {
                TTI_SFPSWAP(0, 2, 0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
                TTI_SFPSWAP(0, 3, 1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            }
            TTI_SFPSWAP(0, 6, 4, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0, 7, 5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0, 6, 2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0, 7, 3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            if constexpr (step == PeakStep::Finish) {
                TTI_SFPSWAP(0, 6, 0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
                TTI_SFPSWAP(0, 7, 1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            }
            TTI_SFPSTORE(6, InstrModLoadStore::FP32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(7, InstrModLoadStore::FP32, ADDR_MOD_6, 64);
        } else {
            TTI_SFPSWAP(0, 4, 2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0, 5, 3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSTORE(4, InstrModLoadStore::FP32, ADDR_MOD_7, 128);
            TTI_SFPSTORE(5, InstrModLoadStore::FP32, ADDR_MOD_6, 192);
        }
    });
#pragma GCC unroll 4
    for (uint32_t i = 1; i < 32; ++i) lltt::replay(0, length);
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    compute_kernel_hw_startup(20, 26);
    cb_wait_front(9, 1);
    const uint32_t count = ckernel::read_tile_value(9, 0, 0);
    for (uint32_t i = 0; i < count; ++i) {
        // Keep CB20's read pointer fixed. Its producer publishes one
        // immutable work/slot pair in CB9 per sixteen input tiles.
        cb_wait_front(20, 16 * (i + 1));
        const uint32_t work = ckernel::read_tile_value(9, 0, i + 1);
        const uint32_t offset = 16 * (work >> 20);
        const uint32_t page = work & 31, active = (work >> 8) & 4095;
        tile_regs_acquire();
        topk_xl_copy_tile_init(20);
        for (uint32_t j = 0; j < 8; j += 2) topk_xl_copy_tile<2048>(20, j, offset + j, active);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::reduce_peak<ckernel::sfpu::PeakStep::FirstFour>, 0, VectorMode::RC_custom)));
        topk_xl_copy_tile<2048>(20, 2, offset + 8, active);
        topk_xl_copy_tile<2048>(20, 4, offset + 10, active);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::reduce_peak<ckernel::sfpu::PeakStep::NextPair>, 0, VectorMode::RC_custom)));
        topk_xl_copy_tile<2048>(20, 4, offset + 12, active);
        topk_xl_copy_tile<2048>(20, 6, offset + 14, active);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::reduce_peak<ckernel::sfpu::PeakStep::Finish>, 0, VectorMode::RC_custom)));
        presort_loaded_page<2048>(page, page != 0);
        tile_regs_commit();
        cb_reserve_back(26, 2);
        tile_regs_wait();
        pack_tile(0, 26);
        pack_tile(1, 26);
        tile_regs_release();
        cb_push_back(26, 2);
    }
    if (count)
        cb_pop_front(20, count * 16);
    clear_sort_scratch<8>();
}
