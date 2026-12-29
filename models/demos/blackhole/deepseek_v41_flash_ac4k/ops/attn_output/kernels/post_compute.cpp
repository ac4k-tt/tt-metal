// SPDX-License-Identifier: Apache-2.0
// Consume each 4-token, 32-column tile as soon as its BF16 Y is widened.
// No intermediate rounding between the 4 residual terms and Y.
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "control.hpp"

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 1, 3);
    constexpr bool packed = get_compile_time_arg_val(1);
    uint32_t slot = 4;
    if constexpr (packed) {
        cb_wait_front(5, 1);
        slot = ckernel::read_tile_value(5, 0, 0);
    }
    const AoGroups<groups> live(slot);
    cb_wait_front(0, groups);
    reconfig_data_format(0, 1);
    matmul_init(0, 1);
    for (uint32_t j = 0; j < 4; ++j) {
        for (uint32_t g = 0; g < groups; ++g) {
            cb_wait_front(1, 1);
            if (!live.contains(g)) {
                cb_pop_front(1, 1);
                continue;
            }
            tile_regs_acquire();
            matmul_tiles(0, 1, g, 0, 0);
            tile_regs_commit();
            cb_pop_front(1, 1);
            tile_regs_wait();
            cb_reserve_back(3, 1);
            pack_tile(0, 3);
            cb_push_back(3, 1);
            tile_regs_release();
        }
    }
}
