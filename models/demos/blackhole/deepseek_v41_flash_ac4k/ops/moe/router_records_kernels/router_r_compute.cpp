// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "router_r_weight.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

#include "../moe_verify_rows.h"

void kernel_main() {
    constexpr uint32_t raw = 0, weights = 1, partial = 2, x = 3, k_tiles = 20;
    compute_kernel_hw_startup(raw, weights, x);
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif
    tilize_init(raw, k_tiles, x);
    cb_wait_front(raw, k_tiles);
    cb_reserve_back(x, k_tiles);
    tilize_block(raw, k_tiles, x);
    cb_push_back(x, k_tiles);
    cb_pop_front(raw, k_tiles);
    tilize_uninit(raw, x);

    pack_reconfig_data_format(x, partial);
    // Tilize configured SrcA for two X faces. Matmul expects four W faces
    // on SrcA and two X faces on SrcB, even though both sources are BF16.
    reconfig_full_operand(weights, x);
    constexpr uint32_t columns = 1;
    matmul_init(x, weights);
    cb_wait_front(x, k_tiles);
    constexpr uint32_t low_tiles = k_tiles;
    static_assert(route_projection::panels % columns == 0);
    for (uint32_t q = 0; q < route_projection::panels; q += columns) {
        constexpr uint32_t chunk = ROUTER_R_TAIL_CHUNK_TILES;
        const bool stream_chunks = q + 1 == route_projection::panels;
        cb_wait_front(weights, stream_chunks ? chunk : k_tiles);
        tile_regs_acquire();
        if (stream_chunks) {
            // Keep the read pointer at the panel base throughout the accumulation.
            for (uint32_t first = 0; first < k_tiles; first += chunk) {
                const uint32_t end = k_tiles - first < chunk ? k_tiles : first + chunk;
                if (first != 0) {
                    cb_wait_front(weights, end);
                }
                for (uint32_t k = first; k < end; ++k) {
                    matmul_tiles(x, weights, k, k, 0);
                }
            }
        } else {
            for (uint32_t k = 0; k < low_tiles; ++k) {
                matmul_tiles(x, weights, k, k, 0);
            }
        }
        tile_regs_commit();
        cb_reserve_back(partial, columns);
        tile_regs_wait();
        for (uint32_t c = 0; c < columns; ++c) {
            pack_tile(c, partial);
        }
        tile_regs_release();
        cb_push_back(partial, columns);
        cb_pop_front(weights, columns * low_tiles);
    }
    cb_pop_front(x, k_tiles);
}
