// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr bool stream = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 1, 2);
    reconfig_data_format(0, 1);
    matmul_init(0, 1);
    cb_wait_front(0, 1);
    cb_reserve_back(2, n);
    if constexpr (!stream)
        cb_wait_front(1, n);
    for (uint32_t j = 0; j < n; ++j) {
        if constexpr (stream)
            cb_wait_front(1, j + 1);
        tile_regs_acquire();
        matmul_tiles(0, 1, 0, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 2);
        cb_push_back(2, 1);
        tile_regs_release();
    }
}
