// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/tilize.h"

// BH fast_tilize_block treats its input column as an index relative to
// the requested block width. Here each core directly unpacks a stripe of
// the 80-tile multicast row, including stripes past the first block.
template <uint32_t Out, uint32_t In = 20>
static inline void tilize_stripe(uint32_t first, uint32_t count) {
    PACK((llk_pack_fast_tilize_row_begin(Out, 0)));
    uint32_t unit = 0;
    for (uint32_t i = 0; i < count;) {
        const uint32_t n = count - i > 4 ? 4 : count - i;
        MATH((llk_math_wait_for_dest_available()));
        PACK((llk_packer_wait_for_math_done()));
        if (n != unit) {
            UNPACK((llk_unpack_fast_tilize_reinit_xdim(n)));
            PACK((llk_pack_fast_tilize_reinit_unit_dim(Out, n)));
            unit = n;
        }
        UNPACK((llk_unpack_fast_tilize_block(In, first, n, i)));
        MATH((llk_math_fast_tilize_block_<DST_ACCUM_MODE>(0, In, 4)));
        PACK((llk_pack_fast_tilize_row_chunk(0, Out, n)));
        MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
        PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
        i += n;
    }
    PACK((llk_pack_fast_tilize_row_end()));
}
