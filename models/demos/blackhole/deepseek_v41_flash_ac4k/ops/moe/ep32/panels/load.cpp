// SPDX-License-Identifier: Apache-2.0
#include "panels.hpp"

void kernel_main() {
    using namespace route_back;
    const uint32_t first = get_arg_val<uint32_t>(1) * 12;
    const uint32_t side = get_arg_val<uint32_t>(0) % 2;
    const uint32_t dests = get_arg_val<uint32_t>(5);
    auto* ids = list();
    uint32_t fill = 0;
    auto reserve = []() {
        cb_reserve_back(orders, 1);
        cb_reserve_back(staging, bundle * part);
    };
    auto publish = [&]() {
        noc_async_read_barrier();
        ptr(get_write_ptr(orders))[0] = fill;
        cb_push_back(staging, bundle * part);
        cb_push_back(orders, 1);
        fill = 0;
    };
    reserve();
    for (uint32_t j = 0; j < dests; ++j) {
        const uint32_t addr = get_arg_val<uint32_t>(6 + j);
        for (uint32_t h = 0; h < slots; ++h) {
            const uint32_t expert = ids[h] - first;
            if (expert >= 12) {
                continue;
            }
            for (uint32_t piece = side; piece < 72; piece += 2) {
                auto* dst = ptr(get_write_ptr(orders)) + 1 + 3 * fill;
                dst[0] = addr >> 8;
                dst[1] = piece;
                dst[2] = h;
                obtain(expert, addr & 255, piece, get_write_ptr(staging) + fill * packet);
                if (++fill == bundle) {
                    publish();
                    reserve();
                }
            }
        }
    }
    publish();
}
