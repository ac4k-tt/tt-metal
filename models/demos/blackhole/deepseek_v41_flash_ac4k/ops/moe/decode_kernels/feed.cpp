// SPDX-License-Identifier: Apache-2.0
#include "plan.h"

void kernel_main() {
    using namespace decode;
    using G = Geometry<0>;
    constexpr uint32_t tiles = 160 / feeders, strip_bytes = tiles * 2048;
    constexpr uint32_t row_bytes = 10240;
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_common_arg_val<uint32_t>(4);
    const auto sparse = TensorAccessor(G::sparse_args, get_common_arg_val<uint32_t>(0), row_bytes);
    Plan<G> plan(rank);
    auto multicast = [](uint32_t dst) {
        return get_noc_multicast_addr(G::ring_x, G::ring_y, G::ring_x, G::ring_y + ring - 1, dst);
    };
    if (worker == 0) {
        constexpr uint32_t size = ((G::local_experts + 3) / 4) * 16;
        noc_async_write_multicast(get_write_ptr(2), multicast(get_write_ptr(2)), size, ring);
        noc_async_write_barrier();
        for (uint32_t r = 0; r < ring; ++r) notify(G::ring_x, G::ring_y + r, metadata_ready);
    }
    const uint32_t scratch = get_write_ptr(9);
    const uint32_t input = get_write_ptr(0) + worker * strip_bytes;
    uint32_t chunk = 0, first = 0;
    for (uint32_t e = 0; e < G::local_experts; ++e) {
        const uint32_t count = plan.counts[e];
        for (uint32_t start = 0; start < count; start += 32, ++chunk) {
            // Blackhole DRAM reads must start on a 64-byte boundary. Gather
            // whole BF16 strips first and scatter their halves from local L1.
            const auto active = count - start < 32 ? count - start : 32;
            const uint32_t staging = scratch + strip_bytes;
            for (uint32_t i = 0; i < active; ++i) {
                const uint32_t tok = plan.order[first + start + i] & 0xffffu;
                const uint64_t src = sparse.get_noc_addr(tok, worker * tiles * 64);
                noc_async_read(src, staging + i * tiles * 64, tiles * 64);
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < active; ++i) {
                const uint32_t dst = scratch + (i / 16) * 1024 + (i % 16) * 32;
                for (uint32_t j = 0; j < tiles; ++j) {
                    const uint32_t src = staging + (i * tiles + j) * 64;
                    noc_async_read(get_noc_addr(src), dst + j * 2048, 32);
                    noc_async_read(get_noc_addr(src + 32), dst + j * 2048 + 512, 32);
                }
            }
            noc_async_read_barrier();
            if (worker == 0) {
                if (chunk >= 2) noc_semaphore_wait_min(local_sem(chunk_free), (chunk - 1) * ring);
                for (uint32_t f = 1; f < feeders; ++f) notify(G::feed_x, G::feed_y + f, grant);
            } else {
                noc_semaphore_wait_min(local_sem(grant), chunk + 1);
            }
            const uint32_t target = input + (chunk & 1) * 32 * row_bytes;
            // Each multicast stays below the Blackhole NoC burst limit.
            for (uint32_t j = 0; j < tiles; j += 4) {
                noc_async_write_multicast(scratch + j * 2048, multicast(target + j * 2048), 8192, ring);
            }
            noc_async_write_barrier();
            if (worker == 0) {
                noc_semaphore_wait_min(local_sem(partial_ready), (chunk + 1) * (feeders - 1));
                for (uint32_t r = 0; r < ring; ++r) notify(G::ring_x, G::ring_y + r, chunk_ready);
            } else {
                notify(G::feed_x, G::feed_y, partial_ready);
            }
        }
        first += count;
    }
    if (worker == 0) noc_semaphore_wait_min(local_sem(chunk_free), chunk * ring);
    noc_async_full_barrier();
}
