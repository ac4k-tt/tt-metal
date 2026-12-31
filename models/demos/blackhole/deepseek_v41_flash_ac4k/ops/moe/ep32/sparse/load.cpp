// SPDX-License-Identifier: Apache-2.0
// Pull the next four locally weighted vectors from the producer L1 rings.
#include "return.hpp"
void kernel_main() {
    using namespace route_back;
    constexpr auto ms = TensorAccessorArgs<2>();
    const auto meta = TensorAccessor(ms, get_common_arg_val<uint32_t>(ports + workers), 64u);
    const uint32_t side = get_arg_val<uint32_t>(0) % 2;
    const uint32_t me = 1u << position(get_arg_val<uint32_t>(1));
    const uint32_t team = get_arg_val<uint32_t>(4);
    const uint32_t start = team & 255, size = team >> 8;
    const uint32_t n = get_arg_val<uint32_t>(5);
    const uint32_t input = get_write_ptr(scratch);
    const uint32_t buf = get_write_ptr(values);
    auto* counters = ptr(input + rows * 64 + 512);
    wait(get_semaphore(armed_load));
    for (uint32_t w = 0; w < workers; ++w) {
        counters[w] = 0;
    }
    uint32_t pending = 0;
    uint32_t ack[bundle] = {};
    auto reserve = []() {
        cb_reserve_back(orders, 1);
        cb_reserve_back(staging, bundle * part);
    };
    auto publish = [&]() {
        noc_async_read_barrier();
        for (uint32_t b = 0; b < pending; ++b) {
            noc_semaphore_inc(lane(ack[b], get_semaphore(returned)), 1);
        }
        ptr(get_write_ptr(orders))[0] = pending;
        cb_push_back(staging, bundle * part);
        cb_push_back(orders, 1);
        pending = 0;
    };
    reserve();
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t code = get_arg_val<uint32_t>(6 + j);
        const uint32_t offset = (code & 255) * rows;
        for (uint32_t r = side; r < rows; r += 2) {
            noc_async_read_page(offset + r, meta, input + r * 64);
        }
        noc_async_read_barrier();
        for (uint32_t r = side; r < rows; r += 2) {
#ifdef LOCAL_PANELS
            const auto* entry = ptr(input + r * 64);
            const uint32_t owners = entry[14];
            if (!entry[0]) {
                continue;
            }
#else
            const uint32_t owners = mask(ptr(input + r * 64));
            if (!(owners & me)) {
                continue;
            }
#endif
            auto* row = ptr(get_write_ptr(orders)) + 1 + 3 * pending;
            row[0] = code >> 8;
            row[1] = r;
            row[2] = pop(owners & (me - 1));
            const uint32_t w = start + (j * (rows / 2) + r / 2) % size;
            const uint32_t unit = counters[w]++;
            wait(ready(w), unit + 1);
            const uint32_t base = get_write_ptr(staging) + pending * part * tile;
            noc_async_read(lane(w, buf + (unit % ring) * part * tile), base, part * tile);
            ack[pending] = w;
            if (++pending == bundle) {
                publish();
                reserve();
            }
        }
    }
    publish();
    noc_async_atomic_barrier();
}
