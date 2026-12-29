// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Retain the SpecIndexer SFPU grid function and BF16 boundaries. Each worker
// owns a full head, so row quantization is independent of the head transpose.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "models/demos/blackhole/deepseek_v41_flash/tt/pf_kernels/fp4_sfpu.h"

#include "grid.h"
#include "register_grid.h"

template <uint32_t out, uint32_t count>
inline void finish_tiles() {
    tile_regs_commit();
    cb_reserve_back(out, count);
    tile_regs_wait();
    for (uint32_t j = 0; j < count; ++j) pack_tile(j, out);
    tile_regs_release();
    cb_push_back(out, count);
    cb_wait_front(out, count);
}

// With four projected tiles the first pack preserves the rotary pair
// in DST. With two separate products, each pack releases the whole
// section. The next pair starts at tile zero with a clean accumulator.
template <bool split>
inline void finish_projected_pair(uint32_t pair) {
#ifdef TRISC_PACK
    static_assert(DST_SYNC_MODE == DstSync::SyncFull);
#endif
    const uint32_t first = split ? 0 : pair * 2;
    if (pair) {
        cb_wait_front(2, 4);
        if constexpr (!split)
            tile_regs_acquire();
        reconfig_data_format(0, 2);
        copy_init(2);
        for (uint32_t j = 0; j < 4; ++j) copy_tile(2, j, first + 2 + j);
    }
    abs_tile_init();
    for (uint32_t j = first; j < first + 2; ++j) {
        if (pair)
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rotate_pairs, j, VectorMode::RC_custom)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::quantize_register_tile, j, VectorMode::RC_custom)));
    }
    tile_regs_commit();
    cb_reserve_back(17, 2);
    tile_regs_wait();
    for (uint32_t j = first; j < first + 2; ++j) pack_tile(j, 17);
    if (split || pair) {
        tile_regs_release();
    } else {
        PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, true, false>()));
    }
    cb_push_back(17, 2);
}
