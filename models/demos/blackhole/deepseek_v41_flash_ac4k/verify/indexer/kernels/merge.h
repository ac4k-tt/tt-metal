// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "packet.h"
#include "resolve.h"
#include "sort_stream.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

inline void global_positions() {
    // The eight physical packets remain resident until CB12 is ready.
    // The reader owns CB18. None of the 4096 labels enters DST.
    cb_wait_front(11, 8);
    cb_pop_front(11, 8);
    auto* meta = reinterpret_cast<ResolvePtr>(ckernel::get_tile_address(9, 0));
#if defined(TRISC_UNPACK)
    share_positions<2>(meta);
#elif defined(TRISC_MATH)
    share_positions<3>(meta);
#else
    share_positions<4>(meta);
#endif
}

inline void sort_addresses() {
    // Each nonnegative 20-bit ID is encoded as the mantissa of a normal
    // float. The increasing encoding makes an ascending SFPU sort exact.
    cb_wait_front(12, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(11, 12);
    copy_init(12);
    copy_tile(12, 0, 0);
    topk_xl_init<512, true>();
    topk_xl_local_sort<512>(0, true);
    topk_xl_rebuild<512, true>(0, true);
    strip_encoding();
    transpose_dest_init<true, false>(19);
    transpose_dest<true, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(19, 1);
    pack_untilize_dest<1, 1>(19, 1, 0, 0);
    cb_push_back(19, 1);
    tile_regs_release();
}
