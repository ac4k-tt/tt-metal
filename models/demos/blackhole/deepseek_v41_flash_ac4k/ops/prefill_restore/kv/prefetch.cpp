// SPDX-License-Identifier: Apache-2.0
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_read.hpp"
#include "pages.hpp"
using namespace restore;

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), port = get_arg_val<uint32_t>(1);
    const Path route(rank, get_arg_val<uint32_t>(2) / get_compile_time_arg_val(0));
    if (port / 2 != route.direction || route.hop == 3) {
        return;
    }
    const uint32_t n = get_arg_val<uint32_t>(4), count = steps(n);
    wait(get_semaphore(1));
    PacketReader<2, 1, bytes> reader;
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t w = port % 2; w < active(n, t); w += 2) {
            wait(ready(w), t + 1);
            reader.read(dest(senders + w, payload(t)));
        }
        reader.drain();
        if (t + depth < count) {
            if (!route.hop) {
                for (uint32_t w = port % 2; w < workers; w += 2) {
                    noc_semaphore_inc(dest(senders + w, get_semaphore(2)), 1);
                }
            } else {
                noc_semaphore_inc(dest(port ^ 2, read_done(t)), 1);
            }
        }
    }
    noc_async_full_barrier();
}
