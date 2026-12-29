// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

void kernel_main() {
    if (!cp::active())
        return;
    constexpr uint32_t id = get_compile_time_arg_val(0);
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x = get_common_arg_val<uint32_t>(0), y = get_common_arg_val<uint32_t>(1);
    cb_wait_front(2, 1);
    if constexpr (id == 0) {
        DeviceZoneScopedN("CP_POOL");
    } else {
        DeviceZoneScopedN("CP_WIK");
    }
    cp::scatter<0, id == 4>(get_read_ptr(2), col, get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3));
    noc_async_write_barrier();
    cp::signal(x, y, id);
}
