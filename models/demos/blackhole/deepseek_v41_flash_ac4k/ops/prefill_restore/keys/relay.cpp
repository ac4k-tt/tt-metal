// SPDX-License-Identifier: Apache-2.0
#include "blocks.hpp"
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_read.hpp"
using namespace keys;
void kernel_main() {
    const Plan plan;
    wait(get_semaphore(1));
    PacketReader<2, 1, bytes> in;
    for (uint32_t i = 0, round = 0; i < plan.length; i += workers, ++round) {
        for (uint32_t c = 0; c < fanin; ++c) {
            if (!plan.send(c)) {
                continue;
            }
            const uint32_t idx = fanin * round + c;
            for (uint32_t w = plan.w % 2; w < plan.active(i); w += 2) {
                wait(ready(w, idx));
                in.read(dest(ports + w, payload(idx)));
            }
            in.drain();
        }
    }
    noc_async_read_barrier();
}
