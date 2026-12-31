// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

// Scan while the other data mover is reading the previous tokens. Poll a
// short prefix first and extend it whenever a sweep made no progress. The
// first unresolved row never blocks a later complete row.
namespace {
using namespace flow;
struct PendingRows {
    const uint32_t total;
    const uint32_t index;
    const uint32_t tickets = get_write_ptr(status);
    const uint32_t metadata = get_write_ptr(scratch);
    uint32_t first = 0, limit = 0, cursor = 0;
    bool advanced = true;

    void poll() {
        if (first == total) {
            return;
        }
        if (cursor >= limit) {
            cursor = first;
            limit = (advanced ? first : limit) + 16;
            if (limit > total) {
                limit = total;
            }
            advanced = false;
        }
        const auto i = cursor++;
        auto* record = ptr(metadata + 64 * i);
        const uint32_t n = *record;
        if (n == terminal) {
            return;
        }
        const uint32_t received = *ptr(tickets + 16 * i);
        if ((received & 255u) < n) {
            return;
        }
        *record = terminal;
        advanced = true;
        if (i == first) {
            do {
                ++first;
            } while (first < total && *ptr(metadata + 64 * first) == terminal);
            cursor = first;
        }
        // Each owned row enters this queue once. Its full capacity is
        // reserved up front so draining output cannot wait for a free slot.
        cb_reserve_back(ready_rows, 1);
        auto* dst = ptr(get_write_ptr(ready_rows));
        dst[0] = i * reducers + index;
        dst[1] = n;
        dst[2] = received >> 8;
        cb_push_back(ready_rows, 1);
    }
};
}  // namespace

void kernel_main() {
    using namespace flow;
    const uint32_t index = get_arg_val<uint32_t>(0);
    const uint32_t count = (rows + reducers - 1 - index) / reducers;
    const auto output = TensorAccessor(result, tensor(5), 10240u);
    uint32_t sent[ports] = {};
    const uint32_t rank = get_arg_val<uint32_t>(1);
    if constexpr (NEARBY_RETURN) {
        wait(get_semaphore(results_ready));
    }
    PendingRows pending{count, index};
    wait(get_semaphore(mask_ready));
    uint32_t remaining = count;
    while (remaining) {
        for (uint32_t i = 0; i < 8; i++) {
            pending.poll();
        }
        if (!cb_pages_available_at_front(final_out, 5)) {
            continue;
        }
        cb_wait_front(orders, 1);
        const uint32_t row = *ptr(get_read_ptr(orders));
        cb_wait_front(final_out, 5);
        // Only the original BF16 pack reaches this queue. Word 13 maps
        // the local reduction slot to the actual owner and output row.
        const auto from = get_read_ptr(final_out);
        const uint32_t item = NEARBY_RETURN ? ptr(pending.metadata + 64 * (row / reducers))[13] : rank * rows + row;
        const uint32_t peer = item / rows, token = item % rows;
        if (!NEARBY_RETURN || rank == peer) {
            noc_async_write(from, output.get_noc_addr(token), half);
            noc_async_write_barrier();
            if constexpr (NEARBY_RETURN) {
                noc_semaphore_inc(addr(0, completed()), 1);
            }
        } else {
            // Reserve one independent BF16 slot on each port per producer.
            const uint32_t side = (token ^ (row >> 1) ^ rank ^ peer) & 1;
            const uint32_t port = get_arg_val<uint32_t>(2 + peer) + side;
            if (sent[port]) {
                wait(output_credit(port), sent[port]);
            }
            noc_async_write(from, addr(port, *ptr(final_ptr(port)) + index * half), half);
            noc_async_write_barrier();
            noc_inline_dw_write(addr(port, output_cmd(index)), remote_mask | (peer << 16) | token);
            ++sent[port];
        }
        cb_pop_front(final_out, 5);
        cb_pop_front(orders, 1);
        --remaining;
    }
    if constexpr (NEARBY_RETURN) {
        for (uint32_t p = 0; p < ports; p++) {
            if (sent[p]) {
                wait(output_credit(p), sent[p]);
            }
            noc_semaphore_inc(addr(p, drained()), 1);
        }
        noc_async_atomic_barrier();
    }
}
