// SPDX-License-Identifier: Apache-2.0
#include "panels.hpp"

void kernel_main() {
    using namespace route_back;
    const auto output = TensorAccessor(zs, get_common_arg_val<uint32_t>(ports + workers + 3), page_bytes);
    const uint32_t w = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2);
    const uint32_t dst = get_write_ptr(inbox);
    signal(0, armed);
    if (w < 32 && w != rank) {
        wait(credit);
        noc_semaphore_inc(get_noc_addr(credit), 0xffffffffu);
        noc_async_atomic_barrier();
        signal(0, peers);
    }
    auto* ids = list();
    uint32_t need = slots;
    for (uint32_t j = 0; j < slots; j++) {
        const uint32_t slot = ids[j] - rank * 12;
        if (slot < 12) {
            obtain(slot, rank, w, dst + j * packet);
            --need;
        }
    }
    noc_async_read_barrier();
    wait(get_semaphore(received), need);
    for (uint32_t j = 0; j < slots; ++j) {
        for (uint32_t k = 0; k < part; ++k) {
            noc_async_write<tile>(dst + (j * part + k) * tile, tile_at(output, (j * 72 + w) * part + k), tile);
        }
        if (j % 4 == 3) {
            noc_async_write_barrier();
        }
    }
    noc_async_full_barrier();
}
