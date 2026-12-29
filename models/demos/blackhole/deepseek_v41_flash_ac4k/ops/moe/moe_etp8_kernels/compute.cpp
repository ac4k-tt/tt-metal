// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t lane_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t inbox_id = 4;
    const uint32_t rank = get_arg_val<uint32_t>(0);
    CircularBuffer inbox(inbox_id);
    compute_kernel_hw_startup(0, inbox_id, 1);
    for (uint32_t stage = 0; stage < 3; ++stage) {
        const uint32_t tiles = (4 >> stage) * lane_tiles;
        // Rank XOR 4/3/1 flips the selected high/medium/low owner bit at each stage.
        // Each surviving interval is contiguous in ORIGINAL output-shard order.
        const uint32_t local_offset = ((rank >> (2 - stage)) & 1u) * tiles;
        CircularBuffer local(stage);
        CircularBuffer next(stage + 1);
        local.wait_front(2 * tiles);
        inbox.wait_front(tiles);
        next.reserve_back(tiles);
        add_init(stage, inbox_id, false);
        for (uint32_t i = 0; i < tiles; i += 4) {
            const uint32_t batch = std::min<uint32_t>(4, tiles - i);
            tile_regs_acquire();
            for (uint32_t t = 0; t < batch; ++t) {
                add_tiles(stage, inbox_id, local_offset + i + t, i + t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < batch; ++t) {
                pack_tile(t, stage + 1);
            }
            tile_regs_release();
        }
        local.pop_front(2 * tiles);
        inbox.pop_front(tiles);
        next.push_back(tiles);
    }
}
