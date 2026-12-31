// SPDX-License-Identifier: Apache-2.0
#include "broadcast.hpp"
using namespace tp_weights;

void kernel_main() {
    constexpr auto spec = TensorAccessorArgs<3>();
    const auto y = TensorAccessor(spec, get_common_arg_val<uint32_t>(0), tile);
    const uint32_t rank = get_arg_val<uint32_t>(0), w = get_arg_val<uint32_t>(1);
    wait(get_semaphore(1));
    // Drain local tiles while the six ports send, then the three sets at
    // hop 1, the three at hop 2 and finally the opposite cube vertex.
    for (uint32_t step = 0; step < 4; ++step) {
        for (uint32_t p = w, j = 0; p < pages; p += workers, ++j) {
            const uint32_t copies = step == 0 || step == 3 ? 1 : directions;
            for (uint32_t d = 0; d < copies; ++d) {
                const uint32_t peer = step == 3 ? (rank ^ 6) : source(rank, d, step);
                if (step) {
                    wait(arrived(j, peer));
                }
                for (uint32_t i = 0; i < block; ++i) {
                    const uint32_t t = p * block + i;
                    if (t >= total) {
                        continue;
                    }
                    const uint32_t dst = (t / run * 8 + peer) * run + t % run;
                    noc_async_write(buf(j, peer) + i * tile, y.get_noc_addr(dst), tile);
                }
            }
        }
    }
    noc_async_write_barrier();
}
