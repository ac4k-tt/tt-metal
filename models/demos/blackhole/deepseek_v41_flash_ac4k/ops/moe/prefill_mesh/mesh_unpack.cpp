// SPDX-License-Identifier: Apache-2.0
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"
#include "mesh_pack.hpp"

void kernel_main() {
    constexpr uint32_t input = 0, output = 16;
    compute_kernel_hw_startup(input, output);
    pack_expert_input();
    reconfig_data_format(input, input);
    pack_reconfig_data_format(12, output);
    pack_untilize_init<8, 8>(input, output);
    CircularBuffer packets(input), rows(output);
    for (uint32_t i = 0; i < 32; ++i) {
        packets.wait_front(9);
        rows.reserve_back(32);
        pack_untilize_block<8, 8>(input, 1, output, 0);
        packets.pop_front(9);
        rows.push_back(32);
    }
    pack_untilize_uninit(output);
}
