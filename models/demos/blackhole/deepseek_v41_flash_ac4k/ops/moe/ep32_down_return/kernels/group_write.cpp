// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

void kernel_main() {
    using namespace flow;
    const auto inbox = TensorAccessor(partial, tensor(4), vec);
    const uint32_t port = get_arg_val<uint32_t>(2), lane = get_arg_val<uint32_t>(3);
    const uint32_t credit = get_semaphore(returned);
    const uint32_t flags = get_write_ptr(status);
    uint32_t sent = 0;
    wait(get_semaphore(can_write));
    const uint32_t base = *ptr(flags);
    while (true) {
        cb_wait_front(orders, 1);
        uint32_t code = *ptr(get_read_ptr(orders));
        cb_pop_front(orders, 1);
        if (code == terminal) {
            break;
        }
        cb_wait_front(weighted, 5);
        const uint32_t from = get_read_ptr(weighted);
        if (code & local_mask) {
            const uint32_t page = code & 65535, row = page / 6;
            const uint32_t pool = row % 2;
            auto physical = page_id(page, pool);
            if constexpr (SPLIT_BANKS) {
                noc_async_write<half>(from, inbox.get_noc_addr(physical), half);
                noc_async_write<half>(from + half, inbox.get_noc_addr(second_half_page(physical), half), half);
            } else {
                noc_async_write(from, inbox.get_noc_addr(physical), vec);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(dest(row % reducers, counter(row)), ready_word(page, pool));
        } else {
            // A returned credit retires exactly one slot of this worker.
            if (sent >= depth) {
                wait(credit, sent - depth + 1);
            }
            const uint32_t entry = lane * depth + sent % depth;
            noc_async_write(from, addr(port, base + entry * vec), vec);
            noc_async_write_barrier();
            noc_inline_dw_write(addr(port, flags + entry * 16), code);
            ++sent;
        }
        cb_pop_front(weighted, 5);
    }
    if (sent) {
        wait(credit, sent);
    }
    noc_inline_dw_write(addr(port, flags + (lane * depth + sent % depth) * 16), terminal);
    noc_async_full_barrier();
}
