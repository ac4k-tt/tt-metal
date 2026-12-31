// SPDX-License-Identifier: Apache-2.0
#include "mm.hpp"

void kernel_main() {
    using namespace flow;
    const auto w = TensorAccessor(ws, tensor(1), 4608u);
    const auto plan = TensorAccessor(ep, tensor(2), 128u);
    const uint32_t col = get_arg_val<uint32_t>(1);
    Broadcast<true> bus;
    uint32_t meta = get_write_ptr(ex);
    uint32_t epochs = 1, resident = local;
    if constexpr (!DENSE_EXPERTS) {
        cb_reserve_back(ex, MAX_EPOCHS);
        noc_async_read_page(0, plan, meta);
        noc_async_read_barrier();
        epochs = *ptr(meta);
        for (uint32_t i = 1; i < epochs; i++) {
            noc_async_read_page(i, plan, meta + 128 * i);
            if ((i & 63u) == 63) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
        cb_push_back(ex, MAX_EPOCHS);
    }
    for (uint32_t g = 0; g < epochs; ++g) {
        if constexpr (DENSE_EXPERTS) {
            cb_reserve_back(ex, 1);
            meta = get_write_ptr(ex);
            noc_async_read_page(g, plan, meta);
            noc_async_read_barrier();
            epochs = *ptr(meta);
            cb_push_back(ex, 1);
        }
        auto* lim = ptr(meta + (DENSE_EXPERTS ? 0 : 128 * g));
        uint32_t prev = 0;
        for (uint32_t e = 0; e < local; e++) {
            uint32_t end = lim[4 + e];
            if (end == prev) {
                continue;
            }
            prev = end;
            const uint32_t expert = DENSE_EXPERTS && (g & 1) ? local - 1 - e : e;
            if (DENSE_EXPERTS && resident == expert) {
                continue;
            }
            resident = expert;
            cb_reserve_back(wt, panel);
            const uint32_t base = get_write_ptr(wt);
            if (bus.sender) {
                for (uint32_t j = 0; j < tiles; j++) {
                    uint32_t k = j + (col & 7);
                    if (k >= tiles) {
                        k -= tiles;
                    }
                    noc_async_read<4608>(w.get_noc_addr((expert * 20 + col) * tiles + k), base + k * 4608, 4608);
                }
                noc_async_read_barrier();
                bus.send(base, panel * 576);
            } else {
                bus.get();
            }
            cb_push_back(wt, panel);
        }
    }
    noc_async_full_barrier();
}
