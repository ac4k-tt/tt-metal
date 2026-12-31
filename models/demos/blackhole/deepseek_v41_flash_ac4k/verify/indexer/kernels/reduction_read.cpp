// SPDX-License-Identifier: Apache-2.0
#include "receive_rows.h"

void kernel_main() {
    constexpr uint32_t sources = get_compile_time_arg_val(0);
    receive_rows<sources, 2, 2>([](uint32_t p) { return get_arg_val<uint32_t>(p); });
}
