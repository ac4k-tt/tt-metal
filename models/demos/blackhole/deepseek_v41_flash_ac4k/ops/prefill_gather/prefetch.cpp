// SPDX-License-Identifier: Apache-2.0
#include "broadcast.hpp"
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_read.hpp"

using namespace tp_weights;

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), port = get_arg_val<uint32_t>(1);
    wait(get_semaphore(1));
    PacketReader<2, 1, bytes> in;
    for (uint32_t step = 0; step < 3; ++step) {
        const uint32_t peer = source(rank, port / 2, step);
        for (uint32_t p = first(port, step); p < pages; p += stride(step)) {
            if (step) {
                wait(ready(step - 1, p));
            }
            const uint32_t xy = get_common_arg_val<uint32_t>(ports + p % workers);
            in.read(get_noc_addr(xy & 255, xy >> 8, buf(p / workers, peer)));
        }
        in.drain();
    }
    noc_async_read_barrier();
}
