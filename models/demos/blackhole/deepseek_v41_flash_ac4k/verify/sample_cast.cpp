// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/typecast.h"

void kernel_main() {
    constexpr auto fp = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bf = static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t count = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 1);
    copy_init(0);
    typecast_tile_init<fp, bf>();
    cb_wait_front(0, count);
    cb_reserve_back(1, count);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile(0, i, 0);
        typecast_tile<fp, bf>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 1);
        tile_regs_release();
    }
    cb_push_back(1, count);
    cb_pop_front(0, count);
}
