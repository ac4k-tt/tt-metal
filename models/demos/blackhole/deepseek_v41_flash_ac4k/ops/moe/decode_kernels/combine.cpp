// SPDX-License-Identifier: Apache-2.0
#include "endpoint.h"
#include "plan.h"

void kernel_main() {
    using namespace decode;
    using G = Geometry<3>;
    static_assert(shards % links == 0 && links == G::senders);
    Endpoint ep;
    Plan<G> plan(ep.rank);
    const auto output = TensorAccessor(G::output_args, get_common_arg_val<uint32_t>(3), row_bytes);
    const uint32_t scratch = get_write_ptr(9);
    ep.begin();
    uint32_t first = 0;
    for (uint32_t e = 0; e < G::local_experts; ++e) {
        noc_semaphore_wait_min(local_sem(shard_ready), (e + 1) * shards);
        const uint32_t count = plan.counts[e];
        const uint32_t base = get_write_ptr(0) + (e & 1) * 32 * row_bytes;
        // Match dm1's balanced contiguous partition, including the partial
        // final shard and experts spanning multiple 32-token chunks.
        for (uint32_t h = 0; h < shards; ++h) {
            const uint32_t n = count / shards + (h < count % shards);
            const uint64_t src = get_noc_addr(G::shard_x + h, G::shard_y, base);
            for (uint32_t i = (worker + links - first % links) % links; i < n; i += links) {
                const uint32_t pair = plan.order[first + i];
                const uint32_t token = pair & 0xffffu;
                const uint32_t mask = pair >> 16;
                noc_async_read(src + i * row_bytes, scratch, row_bytes);
                noc_async_read_barrier();
                for (uint32_t slot = 0; slot < G::slots; ++slot) {
                    if (mask & (1u << slot)) {
                        ep.send(token / G::rows, scratch, output, slot * G::rows + token % G::rows);
                    }
                }
            }
            first += n;
        }
        // dm1 expects one credit from each height shard, even for empty experts.
        for (uint32_t r = 0; r < ring; ++r) notify(G::ring_x, G::ring_y + r, output_ready, shards / links);
    }
    ep.finish();
}
