// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

// Use the expert tilizer's ordinary BF16 destination and BFP8_B packer.
// A general typecast enables precise packing and can round a tie differently.
inline void pack_expert_input() {
    constexpr uint32_t x = 11, packet = 12;
    reconfig_data_format(x, x);
    copy_init(x);
    pack_reconfig_data_format(packet);
    cb_wait_front(x, 8);
    cb_reserve_back(packet, 8);
    for (uint32_t b = 0; b < 8; b += 4) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) {
            copy_tile(x, b + t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) {
            pack_tile(t, packet);
        }
        tile_regs_release();
    }
    cb_push_back(packet, 8);
    cb_pop_front(x, 8);
}
