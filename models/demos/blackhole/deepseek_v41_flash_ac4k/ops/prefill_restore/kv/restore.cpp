// SPDX-License-Identifier: Apache-2.0
#include "pages.hpp"
using namespace restore;

void kernel_main() {
    constexpr auto ps = TensorAccessorArgs<2>();
    constexpr auto ts = TensorAccessorArgs<ps.next_compile_time_args_offset()>();
    constexpr auto spec = TensorAccessorArgs<ts.next_compile_time_args_offset()>();
    constexpr uint32_t users = get_compile_time_arg_val(0), size = get_compile_time_arg_val(1);
    const auto src = TensorAccessor(ps, get_common_arg_val<uint32_t>(xy_count), 512u);
    const auto table = TensorAccessor(ts, get_common_arg_val<uint32_t>(xy_count + 1), size);
    const uint32_t rank = get_arg_val<uint32_t>(0), w = get_arg_val<uint32_t>(1);
    const uint32_t user = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4), count = steps(n);
    const Path route(rank, user / users);
    const uint32_t lane = route.lane(w);
    const uint32_t stripe = w % width;
    const uint32_t layer = stripe < 12 ? stripe / 4 : 3;
    const uint32_t own = layer < 3 ? 64 : 128;
    const uint32_t off = stripe * rows - layer * 64;
    const auto dst = TensorAccessor(spec, get_common_arg_val<uint32_t>(xy_count + 2 + layer), 512u);

    for (uint32_t i = 0; i < depth; ++i) {
        *word(received(i)) = 0;
    }
    noc_semaphore_inc(dest(0, get_semaphore(0)), 1);
    const uint32_t indices = get_write_ptr(3);
    if (!route.hop) {
        // The bound page table can have a non-tile-aligned reserve at the end.
        // Only complete the valid block prefix used by this restore.
        noc_async_read(table.get_noc_addr(user % users), indices, (first + n) * 4);
        noc_async_read_barrier();
    }
    wait(get_semaphore(1));
    for (uint32_t t = 0; t < count; ++t) {
        const uint32_t page = t * batch + w / width;
        if (page >= n) {
            break;
        }
        const uint32_t block = first + page;
        const uint32_t addr = payload(t);
        if (route.hop) {
            wait(received(t), t / depth + 1);
        } else {
            if (t >= depth) {
                wait(get_semaphore(2), t + 1 - depth);
            }
            const uint32_t pos = word(indices)[block] * 320 + stripe * rows;
            for (uint32_t r = 0; r < rows; ++r) {
                noc_async_read<512>(src.get_noc_addr(pos + r), addr + r * 512, 512);
            }
            noc_async_read_barrier();
        }
        if (route.hop < 3) {
            noc_semaphore_inc(dest(lane, ready(w)), 1);
        }
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_write<512>(addr + r * 512, dst.get_noc_addr(block * own + off + r), 512);
        }
        // Do not allow the corresponding sender to reuse this slot
        // until both the local view and the downstream relay have read it.
        noc_async_writes_flushed();
        if (route.hop && t + depth < count) {
            noc_semaphore_inc(dest(lane ^ 2, read_done(t)), 1);
        }
    }
    noc_async_full_barrier();
}
