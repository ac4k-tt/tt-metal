// SPDX-License-Identifier: Apache-2.0
#include "blocks.hpp"
using namespace keys;

void kernel_main() {
    const Plan plan;
    const uint32_t w = plan.w;
    const uint32_t band = w % 5, layer = band < 3 ? band : 3;
    const uint32_t stride = get_common_arg_val<uint32_t>(tables + 4 + layer);
    const uint32_t offset = (plan.user % users) * stride;
    const auto src = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(tables + layer), tile);
    for (uint32_t i = 0; i < max_rounds * 8; ++i) {
        *word(received(i)) = 0;
    }
    noc_semaphore_inc(dest(0, get_semaphore(0)), 1);
    if (plan.rank < fanin) {
        for (uint32_t i = w, n = plan.rank; i < plan.length; i += workers, n += fanin) {
            const uint32_t block = plan.first + i / 5;
            const uint32_t local = offset + (layer == 3 ? 2 * block + band - 3 : block);
            for (uint32_t t = 0; t < planes; ++t) {
                noc_async_read<tile>(src.get_noc_addr(planes * local + t), payload(n) + t * tile, tile);
            }
        }
        noc_async_read_barrier();
    }
    wait(get_semaphore(1));
    for (uint32_t i = w, round = 0; i < plan.length; i += workers, ++round) {
        for (uint32_t c = 0; c < fanin; ++c) {
            const uint32_t idx = round * fanin + c;
            if (c != plan.rank) {
                wait(received(idx));
            }
            const uint32_t children = plan.children(c);
            for (uint32_t d = 0; d < 4; ++d) {
                if (children & (1u << d)) {
                    noc_semaphore_inc(dest(2 * d + (w & 1), ready(w, idx)), 1);
                }
            }
        }
        *word(get_semaphore(2)) = round + 1;
    }
    noc_async_atomic_barrier();
}
