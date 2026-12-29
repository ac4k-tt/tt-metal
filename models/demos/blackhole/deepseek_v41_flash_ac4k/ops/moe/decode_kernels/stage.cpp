// SPDX-License-Identifier: Apache-2.0
#include "plan.h"

void kernel_main() {
    using namespace decode;
    using G = Geometry<0>;
    // Every ring core writes one width slice before signalling this shard.
    for (uint32_t e = 0; e < G::local_experts; ++e) {
        noc_semaphore_wait_min(local_sem(output_ready), (e + 1) * ring);
        for (uint32_t s = 0; s < G::senders; ++s) notify(G::sender_x + s, G::sender_y, shard_ready);
    }
    noc_async_full_barrier();
}
