// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

// The second data mover on port 0 publishes complete Down blocks. Each of
// the two banks has its own retirement count. A fast consumer of bank 1
// must never release bank 0 while another worker is still reading it.
void kernel_main() {
    using namespace flow;
    const auto schedule = TensorAccessor(ep, tensor(2), 128u);
    const uint32_t page = get_write_ptr(scratch);
    for (uint32_t j = 0; j < 2 * bins; j++) {
        *ptr(arrival(0, 0) + j * 16) = 0;
    }
    for (uint32_t i = 0; i < mm; i++) {
        noc_semaphore_inc(dot(i, get_semaphore(start)), 1);
    }
    uint32_t epochs = 1;
    for (uint32_t g = 0; g < epochs; g++) {
        noc_async_read_page(g, schedule, page);
        noc_async_read_barrier();
        epochs = ptr(page)[0];
        const uint32_t prefix = DENSE_EXPERTS ? ptr(page)[31] : 0;
        const uint32_t n = ptr(page)[3] + prefix;
        // An empty epoch still advances every worker's credit sequence.
        const uint32_t chunks = n ? (n + quantum - 1) / quantum : 1;
        for (uint32_t h = 0; h < chunks; h++) {
            const auto remaining = n - h * quantum;
            const auto tiles = remaining > quantum ? quantum : remaining;
            const auto done = arrival(g, h);
            // All matrix writers acknowledge the forwarded prefix once.
            // Each new tile contributes 20 individual column completions.
            const uint32_t end = h * quantum + tiles;
            const uint32_t fresh = end <= prefix ? 0 : (h * quantum >= prefix ? tiles : end - prefix);
            const uint32_t expected = 20 * fresh + ((!h && prefix) ? mm : 0);
            if (expected) {
                wait(done, expected);
            }
            *ptr(done) = 0;
            for (uint32_t w = 0; w < owners; w++) {
                noc_semaphore_inc(owner(w, get_semaphore(group_ready)), 1);
            }
            if constexpr (rolling) {
                // Even an empty batch advances the credit sequence. At this
                // boundary all suffixes are safe and only the previous
                // batch's group readers can still use the shared blocks.
                const uint32_t head_chunks = independent / quantum;
                if (g && h + 1 == (chunks < head_chunks ? chunks : head_chunks)) {
                    const uint32_t prev = g - 1;
                    wait(get_semaphore(retired + prev % 2), owners * (prev / 2 + 1));
                    for (uint32_t i = 0; i < mm; i++) {
                        noc_semaphore_inc(dot(i, get_semaphore(shared_ready)), 1);
                    }
                }
            }
        }
        // A dense writer also needs this batch to finish before reading
        // its unconsumed rows. Readers of g-1 must be done before reuse.
        if ((DENSE_EXPERTS || g > 0) && g + 1 < epochs) {
            if (!rolling && g > 0) {
                const uint32_t previous = g - 1;
                wait(get_semaphore(retired + previous % 2), owners * (previous / 2 + 1));
            }
            for (uint32_t i = 0; i < mm; i++) {
                noc_semaphore_inc(dot(i, get_semaphore(reusable)), 1);
            }
        }
    }
    noc_async_atomic_barrier();
}
