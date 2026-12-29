// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t x = 8, w = 9, scalar = 10, out = 11, width = 8;
    constexpr uint32_t fp32 = 0, u32 = 24;
    compute_kernel_hw_startup<SrcOrder::Reverse>(x, w, out);
    matmul_init(x, w);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    // Distinct FP32 accumulators preserve the two projection boundaries.
    for (uint32_t b = 0; b < 21; ++b) {
        const uint32_t left = b == 20 ? 7 : x;
        cb_wait_front(left, width);
        cb_wait_front(w, width);
        for (uint32_t k = 0; k < width; ++k) {
            matmul_tiles(left, w, k, k, b == 20);
        }
        cb_pop_front(left, width);
        cb_pop_front(w, width);
    }
    add_binary_tile_init();
    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(0);
    cb_wait_front(scalar, 1);
    reconfig_data_format_srca(scalar);
    copy_init(scalar);
    copy_tile(scalar, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    typecast_tile_init<fp32, u32>();
    typecast_tile<fp32, u32>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    cb_pop_front(scalar, 1);
}
