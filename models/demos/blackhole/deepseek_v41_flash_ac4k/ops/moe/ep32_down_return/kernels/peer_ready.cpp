// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

// The other data mover on port 1 consumes the 31 peer credits. Publish
// individual permissions as they arrive. Already available peers can receive
// Down results while another chip is still computing its Gate/Up output.
void kernel_main() {
    using namespace flow;
    const uint32_t rank = get_arg_val<uint32_t>(0), credit = get_arg_val<uint32_t>(1);
    const uint32_t base = get_write_ptr(status) + 1536;
    // Port 0 has seen all local counters and sender masks cleared.
    if constexpr (balance_return_queues) {
        for (uint32_t i = 0; i < owners; ++i) {
            noc_inline_dw_write(owner(i, permissions()), 1u << rank);
        }
    }
    wait(get_semaphore(credits_start));
    uint32_t available = 1u << rank;
    while (available != 0xffffffffu) {
        const auto previous = available;
        for (uint32_t peer = 0; peer < 32; peer++) {
            if (!(available & (1u << peer))) {
                noc_async_read<4>(owner(peer, credit), base + peer * 16, 4);
            }
        }
        noc_async_read_barrier();
        for (uint32_t peer = 0; peer < 32; peer++) {
            if ((available & (1u << peer)) || !*ptr(base + peer * 16)) {
                continue;
            }
            available |= 1u << peer;
            // Keep any credit from the next program in flight.
            noc_semaphore_inc(owner(peer, credit), 0xffffffffu);
        }
        if (previous != available) {
            for (uint32_t port = 0; port < ports; port++) {
                noc_inline_dw_write(addr(port, permissions()), available);
            }
            if constexpr (balance_return_queues) {
                // Readers use this only as a hint. The sender rechecks
                // the receiver's permission for every packet pair.
                for (uint32_t i = 0; i < owners; ++i) {
                    noc_inline_dw_write(owner(i, permissions()), available);
                }
            }
            noc_async_write_barrier();
        }
    }
    noc_async_full_barrier();
}
