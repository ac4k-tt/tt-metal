// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "router_topk.h"
#include "router_bias_layout.h"
#include "router_score_exchange.h"
#include "router_distributed_topk.h"

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    const uint32_t col = get_arg_val<uint32_t>(0), bias_offset = col * 128;
    constexpr uint32_t faces = 2;
    const uint32_t bias_addr = get_arg_val<uint32_t>(1);
    // One chip-local RM page of 384 FP32 values. Each reducer reads 32 once.
    // Projection writes only faces 0 and 1. Faces 2 and 3 of bank zero carry
    // the two bias faces in the same copy_block that supplies all eight partials.
    cb_reserve_back(4, 8);
    constexpr uint32_t bank_zero_page = 0;
    const uint32_t dest = get_write_ptr(4) + bank_zero_page * get_tile_size(4) + route_bias::lower_faces_bytes;
    const uint32_t scratch = get_write_ptr(8);
    // In the streaming path the other RISC may already be gathering an
    // independent tile's rank into CB8[0:3072] while this column loads bias.
    const uint32_t bias_scratch = scratch + 3328;
    noc_async_read(get_noc_addr_from_bank_id<true>(0, bias_addr + bias_offset), bias_scratch, faces * 64);
    noc_async_read_barrier();
    const auto* vec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bias_scratch);
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
#ifdef MOE_WINDOW_ARG
    const uint32_t bias_rows = moe_verify::window().count;
#else
    constexpr uint32_t bias_rows = 16;
#endif
    for (uint32_t face = 0; face < faces; ++face) {
        for (uint32_t row = 0; row < bias_rows; ++row) {
#ifdef MOE_WINDOW_ARG
#pragma GCC unroll 16
#endif
            for (uint32_t i = 0; i < 16; ++i) {
                tile[face * 256 + row * 16 + i] = vec[face * 16 + i];
            }
        }
    }
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(arrived, 8);
    *arrived = 0;
    cb_push_back(4, 8);
    route_distributed::publish_column(col);
}
