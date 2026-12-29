// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t lane_tiles = get_compile_time_arg_val(0);
    constexpr auto input_args = TensorAccessorArgs<1>();
    constexpr uint32_t owner_tiles = 20;  // 640 hidden columns in standard BF16 tiles
    constexpr uint32_t tile_bytes = 32 * 32 * sizeof(uint16_t);
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const uint32_t lane_offset = get_arg_val<uint32_t>(1);

    // Pack this lane's contiguous tile interval from each of the 8 original TP shards into L1.
    Noc noc;
    CircularBuffer local(0);
    local.reserve_back(8 * lane_tiles);
    uint32_t dst = local.get_write_ptr();
    for (uint32_t owner = 0; owner < 8; ++owner) {
        for (uint32_t i = 0; i < lane_tiles; ++i) {
            const uint32_t input_tile = owner * owner_tiles + lane_offset + i;
            noc.async_read(input, CoreLocalMem<uint32_t>(dst), tile_bytes, {.page_id = input_tile}, {}, {});
            dst += tile_bytes;
        }
    }
    noc.async_read_barrier();
    local.push_back(8 * lane_tiles);
}
