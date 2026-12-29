// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 1, 2);
    reconfig_data_format(0, 1);
    matmul_init(0, 1);
    cb_wait_front(0, 1);
    cb_reserve_back(2, n);
    cb_reserve_back(6, n);
    // Preserve FP32 between the two matrix products, including the
    // intermediate packing boundary. No global write of the four streams.
    for (uint32_t j = 0; j < n; ++j) {
        cb_wait_front(1, j + 1);
        tile_regs_acquire();
        matmul_tiles(0, 1, 0, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 2);
        tile_regs_release();
        cb_push_back(2, 1);
    }
    cb_wait_front(5, 1);
    pack_reconfig_data_format(6);
    reconfig_data_format(5, 2);
    matmul_init(5, 2);
    cb_wait_front(2, n);
    for (uint32_t j = 0; j < n; ++j) {
        tile_regs_acquire();
        matmul_tiles(5, 2, 0, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 6);
        tile_regs_release();
        cb_push_back(6, 1);
    }
}
