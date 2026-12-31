// SPDX-License-Identifier: Apache-2.0
#include "mesh_sum.hpp"
#include "packet_read.hpp"
using namespace sum32;

void kernel_main() {
    wait(get_semaphore(2));
    const uint32_t commands = get_arg_val<uint32_t>(4);
    const uint32_t pages = get_write_ptr(output);
    PacketReader<staging, burst, packet> in;
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = live_rows(64);
#endif
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t k = 0; k < commands; ++k) {
#ifdef PREFILL_LENGTH_WORD
            const uint32_t word = command(k);
            if ((word >> 24) * rows >= valid) {
                continue;
            }
            const uint32_t code = word & 0xffffffu;
#else
            const uint32_t code = command(k);
#endif
            const uint32_t step = (code >> 3) & 31;
            for (uint32_t w = code & 7; w < workers; w += ports) {
                wait(ready(w, step), half + 1);
                for (uint32_t j = 0; j < slots; ++j) {
                    in.read(worker(w, pages + ((step % window) * slots + j) * packet));
                }
            }
            in.drain();
            // The source can be retired once all packets have moved to the port.
            // Distinct steps may use different ports and retire out of order.
            for (uint32_t w = code & 7; w < workers; w += ports) {
                noc_semaphore_inc(worker(w, consumed(step)), 1);
            }
        }
    }
    noc_async_full_barrier();
}
