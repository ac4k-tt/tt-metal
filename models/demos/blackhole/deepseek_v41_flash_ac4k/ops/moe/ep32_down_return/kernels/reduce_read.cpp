// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

// A slot contains up to six contiguous FP32 contributions. The row and
// count are published only after that slot's own NoC reads have completed.
void kernel_main() {
    using namespace flow;
    const auto inbox = TensorAccessor(partial, tensor(4), vec);
    const auto back = TensorAccessor(rec, tensor(3), 2048u);
    const uint32_t index = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(1);
    const uint32_t count = (rows + reducers - 1 - index) / reducers;
    const uint32_t tickets = get_write_ptr(status), metadata = get_write_ptr(scratch);
    for (uint32_t i = 0; i < count; i++) {
        *ptr(tickets + 16 * i) = 0;
    }
    signal(0, armed);
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t key = rank * rows + i * reducers + index;
        noc_async_read<64>(back.get_noc_addr(key / 32, (key % 32) * 64), metadata + 64 * i, 64);
        if ((i & 255) == 255) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < count; i++) {
        *ptr(metadata + 64 * i) = pop(ptr(metadata + 64 * i)[14]);
    }
    *ptr(get_semaphore(mask_ready)) = 1;

    constexpr uint32_t slots = 4;
    uint32_t row[slots], groups[slots];
    const uint32_t first = get_write_ptr(src);
    uint32_t issued = 0, posted = 0;
    while (posted < count) {
        const uint32_t in_flight = issued - posted;
        // Never wait to form a batch. If the next token is unavailable,
        // retire the oldest outstanding transfer immediately.
        if (issued < count && in_flight < slots &&
            (!in_flight ||
             (cb_pages_available_at_front(ready_rows, 1) && cb_pages_reservable_at_back(src, (in_flight + 1) * 30)))) {
            const auto slot = issued % slots;
            cb_wait_front(ready_rows, 1);
            auto* item = ptr(get_read_ptr(ready_rows));
            row[slot] = item[0];
            groups[slot] = item[1];
            const uint32_t upper = item[2];
            cb_pop_front(ready_rows, 1);
            cb_reserve_back(src, (in_flight + 1) * 30);
            const uint32_t base = first + slot * 6 * vec;
            noc_async_read_set_trid(1 + slot);
            for (uint32_t i = 0; i < groups[slot]; i++) {
                const auto page = page_id(row[slot] * 6 + i, (upper >> i) & 1);
                noc_async_read<half>(inbox.get_noc_addr(page), base + i * vec, half);
                noc_async_read<half>(inbox.get_noc_addr(second_half_page(page), half), base + i * vec + half, half);
            }
            if (!groups[slot]) {
                // Invalid positions contribute a zero row. Do not consume a
                // stale slot from a different invocation.
                for (uint32_t off = 0; off < vec; off += MEM_ZEROS_SIZE) {
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), base + off, MEM_ZEROS_SIZE);
                }
            }
            ++issued;
        } else {
            const auto slot = posted % slots;
            noc_async_read_barrier_with_trid(1 + slot);
            cb_push_back(src, 30);
            cb_reserve_back(scales, 1);
            *ptr(get_write_ptr(scales)) = groups[slot];
            cb_push_back(scales, 1);
            cb_reserve_back(orders, 1);
            *ptr(get_write_ptr(orders)) = row[slot];
            cb_push_back(orders, 1);
            ++posted;
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_atomic_barrier();
}
