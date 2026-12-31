// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"

// Local scores use 512 elements and block peaks use 2,048. A partial
// last tile always passes its valid length to the same TopK XL primitive.
template <uint32_t K>
FORCE_INLINE void copy_score_page(CircularBuffer& input, uint32_t dst, uint32_t active) {
    static_assert(K == 512 || K == 2048);
    constexpr uint32_t tiles = K == 512 ? 1 : 2;
    const uint32_t cb = input.get_cb_id();
    input.wait_front(tiles);
    topk_xl_copy_tile_init(cb);
    topk_xl_copy_tile<K>(cb, dst, 0, active);
    input.pop_front(tiles);
}
