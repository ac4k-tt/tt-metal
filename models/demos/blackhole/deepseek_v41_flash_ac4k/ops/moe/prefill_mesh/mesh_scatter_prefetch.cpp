// SPDX-License-Identifier: Apache-2.0
#include "mesh_scatter.hpp"
#include "packet_read.hpp"
using namespace scatter32;

void kernel_main() {
    // DM0 has initialized the readiness counters and observed the local
    // startup fence. Overlap DM1's next NoC read with DM0's Fabric traffic.
    wait(get_semaphore(3));
    const uint32_t commands = get_arg_val<uint32_t>(4);
    PacketReader<2, 1, packet> in;
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = live_rows(base() + 32832);
#endif
    for (uint32_t step = 0; step < commands; ++step) {
        const uint32_t code = get_arg_val<uint32_t>(step + 5);
        const uint32_t from = (code >> 3) & 31;
        for (uint32_t p = code & 7; p < rows; p += 8) {
#ifdef PREFILL_LENGTH_WORD
            if (!live_packet(valid, (code >> 3) & 31, p)) continue;
#endif
            if (from) {
                wait(ready(p, from));
            }
            const uint32_t w = p % workers, j = p / workers;
            const uint32_t xy = get_common_arg_val<uint32_t>(ports + planners + w);
            in.read(get_noc_addr(xy & 255, xy >> 8, local(from * slots + j)));
        }
        in.drain();
    }
    noc_async_read_barrier();
}
