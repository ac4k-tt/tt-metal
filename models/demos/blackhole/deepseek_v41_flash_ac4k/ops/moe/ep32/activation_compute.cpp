// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    compute_kernel_hw_startup(0, 0, 16);
    copy_init(0);
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t units = get_compile_time_arg_val(1) * 5 / 32;
    for (uint32_t j = get_arg_val<uint32_t>(0); j < units; j += cores) {
        cb_wait_front(0, 32);
        cb_reserve_back(16, 32);
        for (uint32_t t = 0; t < 32; t += 8) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 8; k++) {
                copy_tile(0, t + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 8; k++) {
                pack_tile(k, 16);
            }
            tile_regs_release();
        }
        cb_pop_front(0, 32);
        cb_push_back(16, 32);
    }
}
