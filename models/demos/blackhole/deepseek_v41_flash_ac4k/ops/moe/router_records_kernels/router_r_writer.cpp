// SPDX-License-Identifier: Apache-2.0
#include "router_r_input.h"
#include "router_r_weight.h"

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t group = get_arg_val<uint32_t>(1);
    // BRISC shares X while NCRISC streams the first weight panel on the other NoC.
    // CB0 has one producer per build, and no math operation touches raw X
    // until this producer publishes the completed [T,640] slice.
#ifdef MOE_WINDOW_ARG
    route_input::read_and_share(bank, get_arg_val<uint32_t>(2));
#else
    if (group == 0) {
        route_input::read_and_share(bank, get_arg_val<uint32_t>(2));
    } else {
        route_input::receive();
    }
#endif
    const uint32_t partial_base = get_write_ptr(4);
    const uint32_t slice = route_input::logical_k_slice(bank);
    constexpr uint32_t ready_increment = 1;
    for (uint32_t n = group; n < 12; n += route_projection::rows) {
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * n);
        const uint32_t y = get_arg_val<uint32_t>(5 + 2 * n);
        cb_wait_front(2, 1);
        // T<=12: the first two tile faces contain every live FP32 row.
        const uint32_t slot = partial_base + slice * get_tile_size(4);
        {
            {
                noc_async_write(get_read_ptr(2), get_noc_addr(x, y, slot), 2048);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), ready_increment);
        cb_pop_front(2, 1);
    }
    noc_async_atomic_barrier();
}
