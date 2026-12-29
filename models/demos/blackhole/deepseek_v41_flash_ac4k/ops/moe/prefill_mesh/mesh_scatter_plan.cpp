// SPDX-License-Identifier: Apache-2.0
#include "mesh_scatter.hpp"

using namespace scatter32;

// Split the local experts across twelve planners. Each planner computes
// eight exclusive prefixes across all workers, then adds the region base.
void kernel_main() {
    constexpr auto count_spec = TensorAccessorArgs<1>();
    constexpr auto start_spec = TensorAccessorArgs<count_spec.next_compile_time_args_offset()>();
    const auto counts = TensorAccessor(count_spec, get_arg_val<uint32_t>(0), 1536u);
    const auto starts = TensorAccessor(start_spec, get_arg_val<uint32_t>(1), 1536u);
    const uint32_t rank = get_arg_val<uint32_t>(2), i = get_arg_val<uint32_t>(3);
    const uint32_t first = (rank / 8) * experts, begin = first + 8 * i;
    const uint32_t count = base(), start = base() + 1536;
    const uint32_t block = base() + 3072;
    const uint32_t piece = 8 * 4;
    for (uint32_t e = 0; e < 384; ++e) {
        words(count)[e] = 0;
        words(start)[e] = 0;
    }
    // The leader must finish clearing before other planners can write counts.
    noc_semaphore_inc(addr(0, get_semaphore(0)), 1);
    wait(get_semaphore(1), workers);
    for (uint32_t w = 0; w < workers; ++w) {
        noc_async_read(worker(w, base() + hist + i * piece), block + w * piece, piece);
    }
    noc_async_read_barrier();
    for (uint32_t e = 0; e < 8; ++e) {
        uint32_t sum = 0;
        for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t n = words(block)[8 * w + e];
            words(block)[8 * w + e] = sum;
            sum += n;
        }
        words(count)[begin + e] = sum;
    }
    if (i) {
        noc_async_write(count + 4 * begin, planner(0, count + 4 * begin), piece);
        noc_async_write_barrier();
        noc_semaphore_inc(planner(0, get_semaphore(2)), 1);
        wait(get_semaphore(2));
        noc_async_read(planner(0, start + 4 * begin), start + 4 * begin, piece);
        noc_async_read_barrier();
    } else {
        wait(get_semaphore(2), planners - 1);
        uint32_t next = 0;
        for (uint32_t e = first; e < first + experts; ++e) {
            words(start)[e] = next;
            next += (words(count)[e] + 31) & ~31u;
        }
        for (uint32_t p = 1; p < planners; ++p) {
            noc_semaphore_inc(planner(p, get_semaphore(2)), 1);
        }
        noc_async_write(count, counts.get_noc_addr(0), 1536);
        noc_async_write(start, starts.get_noc_addr(0), 1536);
    }
    for (uint32_t w = 0; w < workers; ++w) {
        for (uint32_t e = 0; e < 8; ++e) {
            const uint32_t pos = w * 8 + e;
            words(block)[pos] = words(block)[pos] + words(start)[begin + e];
        }
        noc_async_write(block + w * piece, worker(w, base() + cursors + i * piece), piece);
    }
    noc_async_write_barrier();
    for (uint32_t w = 0; w < workers; ++w) {
        noc_semaphore_inc(worker(w, get_semaphore(2)), 1);
    }
    noc_async_atomic_barrier();
}
