// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    static_assert(DST_ACCUM_MODE);
    constexpr uint32_t reducers = REDUCERS;
    constexpr uint32_t src = 5, scales = 6, out = 17;
    compute_kernel_hw_startup(src, src, out);
    copy_init(src);
    add_binary_tile_init();
    for (uint32_t row = get_arg_val<uint32_t>(0); row < REQUEST_ROWS; row += reducers) {
        cb_wait_front(scales, 1);
        uint32_t count = read_tile_value(scales, 0, 0);
        cb_wait_front(src, 30);
        cb_reserve_back(out, 5);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 5; j++) {
            copy_tile(src, j, j);
        }
        for (uint32_t i = 1; i < count; i++) {
            for (uint32_t j = 0; j < 5; j++) {
                copy_tile(src, 5 * i + j, 5);
                add_binary_tile<ckernel::DstRoundingMode::NearestEven>(j, 5, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 5; j++) {
            pack_tile(j, out);
        }
        tile_regs_release();
        cb_push_back(out, 5);
        cb_pop_front(src, 30);
        cb_pop_front(scales, 1);
    }
}
