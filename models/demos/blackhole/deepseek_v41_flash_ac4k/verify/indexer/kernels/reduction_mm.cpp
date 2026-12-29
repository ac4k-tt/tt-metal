// SPDX-License-Identifier: Apache-2.0
#include "reduce_rows.h"

void kernel_main() {
    constexpr uint32_t sources = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 14, 16);
    clear_accumulators<4>();
    reduce_rows<sources, 2>();
}
