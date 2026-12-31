// SPDX-License-Identifier: Apache-2.0
#include "topk_rows.h"
#include "clear_scratch.h"
#include "block_bitmap.h"
#include "block_merge.h"

void kernel_main() {
    compute_kernel_hw_startup(get_compile_time_arg_val(0), 17);
    pack_untilize_dest_init<2, 2>(17);
    cb_wait_front(9, 1);
    const uint32_t count = ckernel::read_tile_value(9, 0, 0);
    if (!count)
        return;
    auto* meta = reinterpret_cast<BitmapPtr>(ckernel::get_tile_address(9, 0));
    tile_regs_acquire();
    pick_sorted_blocks(count);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(17, 1);
    // Bitmap scatter is indifferent to the order of 16-element slices.
    pack_untilize_dest<2, 2>(17, 1, 0, 2);
    cb_push_back(17, 1);
    tile_regs_release();
#if defined(TRISC_UNPACK)
    build_bitmap<2>(meta);
#elif defined(TRISC_MATH)
    build_bitmap<3>(meta);
#else
    build_bitmap<4>(meta);
#endif
    clear_sort_scratch<8>();
}
