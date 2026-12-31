// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace decode {
constexpr uint32_t ring = 8, feeders = 8, shards = 4;
constexpr uint32_t metadata_ready = 0, chunk_ready = 1, chunk_free = 2, output_ready = 3;
constexpr uint32_t grant = 5, partial_ready = 6, shard_ready = 7;

inline auto* local_sem(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

inline void notify(uint32_t x, uint32_t y, uint32_t id, uint32_t value = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(id)), value);
}

// Vertical ring and feed columns, horizontal shard and sender rows. The host validates each NoC range.
template <uint32_t base>
struct Geometry {
    static constexpr uint32_t rows = get_compile_time_arg_val(base);
    static constexpr uint32_t slots = get_compile_time_arg_val(base + 1);
    static constexpr uint32_t experts = get_compile_time_arg_val(base + 2);
    static constexpr uint32_t local_experts = get_compile_time_arg_val(base + 3);
    static constexpr uint32_t drain_x = get_compile_time_arg_val(base + 4);
    static constexpr uint32_t drain_y = get_compile_time_arg_val(base + 5);
    static constexpr uint32_t ring_x = get_compile_time_arg_val(base + 6);
    static constexpr uint32_t ring_y = get_compile_time_arg_val(base + 7);
    static constexpr uint32_t feed_x = get_compile_time_arg_val(base + 8);
    static constexpr uint32_t feed_y = get_compile_time_arg_val(base + 9);
    static constexpr uint32_t shard_x = get_compile_time_arg_val(base + 10);
    static constexpr uint32_t shard_y = get_compile_time_arg_val(base + 11);
    static constexpr uint32_t sender_x = get_compile_time_arg_val(base + 12);
    static constexpr uint32_t sender_y = get_compile_time_arg_val(base + 13);
    static constexpr uint32_t senders = get_compile_time_arg_val(base + 14);
    static constexpr auto map_args = TensorAccessorArgs<base + 15>();
    static constexpr auto sparse_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    static constexpr auto output_args = TensorAccessorArgs<sparse_args.next_compile_time_args_offset()>();
};

// Decode ownership is constant along each lane. Replace the lookup page by
// the inverse local expert index, then bucket (row, slot mask) pairs in token order.
// The same ordering is reconstructed on the input and return workers.
template <class G>
struct Plan {
    static constexpr uint32_t tokens = 4 * G::rows;
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    uint32_t table = get_write_ptr(8);
    uint32_t fields = table + G::experts * 2;
    volatile tt_l1_ptr uint32_t* cursor =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fields + tokens * 16);
    volatile tt_l1_ptr uint32_t* order = cursor + G::local_experts;

    explicit Plan(uint32_t rank) {
        const auto map = TensorAccessor(G::map_args, get_common_arg_val<uint32_t>(2), G::experts * 2);
        noc_async_read(map.get_noc_addr(rank), table, G::experts * 2);
        noc_async_read(get_noc_addr(G::drain_x, G::drain_y, get_common_arg_val<uint32_t>(1)), fields, tokens * 16);
        noc_async_read_barrier();
        auto* lookup = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(table);
        auto* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(fields);
        uint32_t local = 0;
        for (uint32_t e = 0; e < G::experts; ++e) {
            lookup[e] = (lookup[e] == rank) ? local++ : 0xffffu;
        }
        ASSERT(local == G::local_experts);
        static_assert(G::local_experts <= 256 && G::slots <= 8);
        for (uint32_t e = 0; e < local; ++e) counts[e] = 0;
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t s = 0; s < G::slots; ++s) {
                const auto selected = ids[t * 8 + s];
                const auto e = selected < G::experts ? lookup[selected] : 0xffffu;
                ids[t * 8 + s] = 0;
                if (e >= local) continue;
                // Forced and padded routes can repeat an expert. Keep a single
                // activation per token, so each stage always fits 32 rows.
                uint32_t mask = 1u << s;
                for (uint32_t j = s + 1; j < G::slots; ++j) {
                    if (ids[t * 8 + j] == selected) {
                        mask |= 1u << j;
                        ids[t * 8 + j] = 0xffffu;
                    }
                }
                ids[t * 8 + s] = (mask << 8) | e;
                counts[e] = counts[e] + 1;
            }
        }
        uint32_t start = 0;
        for (uint32_t e = 0; e < local; ++e) {
            cursor[e] = start;
            start += counts[e];
        }
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t s = 0; s < G::slots; ++s) {
                const uint32_t record = ids[t * 8 + s];
                if (record != 0) {
                    const uint32_t e = record & 0xffu;
                    const auto pos = cursor[e];
                    order[pos] = ((record >> 8) << 16) | t;
                    cursor[e] = pos + 1;
                }
            }
        }
    }
};
}  // namespace decode
