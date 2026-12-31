// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "phrase_tiles.h"
#include "gate_packet.h"
#if defined(ENGRAM_K3TILE)
#include "projection_control.h"
#include "live_packet.h"
#endif

#ifdef TRISC_MATH
#include "sfpi.h"
#include "gate_key.h"
#include "gate_update.h"
#include "phrase_expand.h"
namespace ckernel::sfpu {
inline void expand_rows() {
    expand_phrase_words<get_compile_time_arg_val(0) / 12, engram::ProjectionE::height == 16>();
}
constexpr uint32_t stat_pitch = ENGRAM_STAT_BANDS;
constexpr uint32_t stat_slot(uint32_t g) {
#ifdef ENGRAM_TWIN
    return g < 3 ? g : g + 7;
#else
    return g;
#endif
}

// X and w are known before either key arrives. The original layout
// uses DST 0..3 for X*w, 4 for a and 5 for the packed weights.
inline void prepare_x(uint32_t h) { prepare_compact<get_compile_time_arg_val(0) / 4>(h); }

// Consume the four keys in two pairs. The FP32 cross-product retains
// the per-column order of accumulate(). No BF16 product is stored.
inline void key_pair(uint32_t base) {
    using namespace sfpi;
#pragma GCC unroll 1
    for (uint32_t g = 0; g < get_compile_time_arg_val(0) / 4; ++g) {
        const uint32_t addr = 128 + stat_slot(g);
        vFloat b = 0.0f, z = 0.0f;
        if (base != 0) {
            b = dst_reg[addr + stat_pitch];
            z = dst_reg[addr + 2 * stat_pitch];
        }
#pragma GCC unroll 2
        for (uint32_t tile = 0; tile < 2; ++tile) {
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t p = tile * 32 + (g / 4) * 16 + (g % 4) * 2 + (i / 2) * 8 + i % 2;
                vFloat xw = dst_reg[base + p], key = dst_reg[160 + p];
                b = b + key * key;
                z = z + xw * key;
            }
        }
        dst_reg[addr + stat_pitch] = b;
        dst_reg[addr + 2 * stat_pitch] = z;
    }
}

inline void update(uint32_t bands, uint32_t x_base) { update_values<4, true>(bands, x_base); }
}  // namespace ckernel::sfpu
#endif

#include "worker_id.h"
#include "key_slots.h"

inline uint32_t engram_column() { return engram::column(get_absolute_logical_x(), get_absolute_logical_y()); }

void kernel_main() {
    constexpr uint32_t bands = get_compile_time_arg_val(0) / 4;
    constexpr uint32_t streams = 2;
    if (engram::phrase_role(engram_column()) < 48) {
        compute_kernel_hw_startup(18, 11);
        copy_init(18);
#ifdef ENGRAM_K3TILE
        static_assert(get_compile_time_arg_val(0) == 24);
        const auto token = engram_control::wait_layout(ENGRAM_K3TILE * L1_ALIGNMENT);
        const LivePacket<4> layout{token};
        const bool half_tile = layout.short_operand();
#endif
        // The image initializes SFPU config and ADDR_MOD_7 per operation.
        // Our custom SFPI loop bypasses the built-in unary op initializers.
        MATH((ckernel::llk_math_sfpu_init_once()));
        tile_regs_acquire();
        {
            cb_wait_front(20, 1);
            copy_tile(20, 0, 5);
        }
        cb_wait_front(18, 1);
        copy_tile(18, 0, 4);
#ifdef ENGRAM_K3TILE
        if (half_tile) {
#ifdef ENGRAM_FIT16
            if (layout.mask() != 15) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::expand_live_slots, 0, VectorMode::None, layout.mask(), layout.rows())));
            } else
#endif
            {
#ifdef ENGRAM_K3FAST
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::expand_four_compact, 0, VectorMode::None)));
#else
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::expand_four_per_slot, 0, VectorMode::None)));
#endif
            }
        } else
#endif
        {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::expand_rows, 0, VectorMode::None)));
        }
        tile_regs_commit();
        tile_regs_wait();
        static_assert(engram::ProjectionE::height == 32 || get_compile_time_arg_val(0) == 12);
#ifdef ENGRAM_K3TILE
        const uint32_t pages = half_tile ? 2 : 4;
#else
        constexpr uint32_t pages = engram::ProjectionE::pages;
#endif
        cb_reserve_back(11, pages);
        for (uint32_t i = 0; i < pages; ++i) pack_tile(i, 11);
        cb_push_back(11, pages);
        tile_regs_release();
        pack_reconfig_data_format(3);
    } else {
        compute_kernel_hw_startup(1, 3);
    }
    copy_init(1);
    MATH((ckernel::llk_math_sfpu_init_once()));
    cb_wait_front(2, 1);
    // Spill the second key's X first and retain the first in DST. The
    // host packs w in consumption order. X and the final updates stay in
    // model order. Only the two initial X tile offsets need to change.
    constexpr uint32_t head = 0;
    static_assert(ENGRAM_STAT_BANDS == 3 && (bands == 3 || bands == 6));
    constexpr uint32_t spill = 2 + bands / 3;
    cb_wait_front(1, 8);
    tile_regs_acquire();
    copy_block(1, 4 * (head ^ 1), 0, 4);
    copy_tile(2, 0, 5);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::prepare_x, 0, VectorMode::None, 1)));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(19, spill);
    for (uint32_t i = 0; i < spill; ++i) pack_tile(i, 19);
    cb_push_back(19, spill);
    tile_regs_release();
    for (uint32_t h = 0; h < streams; ++h) {
        tile_regs_acquire();
        if (!h) {
            copy_block(1, 4 * head, 0, 4);
            copy_tile(2, 0, 5);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::prepare_x, 0, VectorMode::None, 0)));
        } else {
            cb_wait_front(19, spill);
            // The last restored tile holds a. No format conversion.
            copy_init(19);
            copy_block(19, 0, 0, spill);
            cb_pop_front(19, spill);
        }
        cb_wait_front(0, (h + 1) * engram::inbox_tiles);
        DeviceZoneScopedN("ENGRAM_PARTIAL");
        reconfig_data_format_srca(1, 0);
        copy_init(0);
        copy_block(0, engram::inbox_tiles * h, 4, engram::inbox_tiles);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::compact_keys<bands, 0, 4>, 0, VectorMode::None)));
        reconfig_data_format_srca(0, 1);
        copy_init(1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(3, 1);
        pack_tile(spill - 1, 3);
        cb_push_back(3, 1);
        tile_regs_release();
    }
    cb_wait_front(0, engram::inbox_tiles * (streams + 1));
    for (uint32_t h = 0; h < streams; ++h) {
        cb_wait_front(4, h + 1);
        DeviceZoneScopedN("ENGRAM_UPDATE");
        tile_regs_acquire();
        copy_block(1, h * 4, 0, 4);
        reconfig_data_format_srca(1, 0);
        copy_init(0);
        constexpr uint32_t v_slot = 4;
        for (uint32_t i = 0; i < 4; i += 4) {
            copy_block(0, engram::inbox_tiles * streams + i, v_slot, engram::inbox_tiles);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::update, 0, VectorMode::None, bands, i * 32)));
        }
        reconfig_data_format_srca(0, 1);
        copy_init(1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(5, 4);
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, 5);
        cb_push_back(5, 4);
        tile_regs_release();
    }
}
