// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    CircularBuffer info(1), in(0), tmp(16);
    info.wait_front(1);
    const uint32_t count = read_tile_value(1, 0, 0);
    for (uint32_t item = 0; item < count; ++item) {
        const uint32_t dest = item < n ? 17 : 18;
        CircularBuffer out(dest);
        reconfig_data_format_srca(0);
        pack_reconfig_data_format(16);
        pack_untilize_init<8, 32>(0, 16);
        in.wait_front(32);
        tmp.reserve_back(32);
        for (uint32_t b = 0; b < 4; ++b) {
            pack_untilize_block<8, 32>(0, 1, 16, b);
            in.pop_front(8);
        }
        pack_untilize_uninit(16);
        tmp.push_back(32);
        // Face rows are still the original contiguous groups of 16 values.
        // Only permute these groups. No routed row crosses another's block.
        tmp.wait_front(32);
        reconfig_data_format_srca(16);
        pack_reconfig_data_format(dest);
        copy_init(16);
        out.reserve_back(32);
        for (uint32_t b = 0; b < 32; b += 8) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 8; ++t) {
                copy_tile(16, b + t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 8; ++t) {
                pack_tile<true>(t, dest, b + t);
            }
            tile_regs_release();
        }
        tmp.pop_front(32);
        out.push_back(32);
    }
}
