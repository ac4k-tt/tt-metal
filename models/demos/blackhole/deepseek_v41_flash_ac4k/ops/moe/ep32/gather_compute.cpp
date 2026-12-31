// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    const uint32_t id = get_arg_val<uint32_t>(0);
    cb_wait_front(15, 1);
    const uint32_t strips = read_tile_value(15, 0, 0) * 10;
    if (id < strips) {
        compute_kernel_lib::tilize<16, 0, 16>((strips + cores - 1 - id) / cores);
    }
}
