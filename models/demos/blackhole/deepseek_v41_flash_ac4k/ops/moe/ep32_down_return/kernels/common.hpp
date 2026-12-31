// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace flow {
constexpr uint32_t rows = REQUEST_ROWS;
constexpr uint32_t ports = 8, owners = GROUP_CORES, lanes = ROW_LANES, mm = lanes * 20;
constexpr uint32_t reducers = REDUCERS, nr = (rows + reducers - 1) / reducers;
constexpr uint32_t local = EP32_EXPERTS, vec = 20480, half = vec / 2;
constexpr uint32_t raw = 8, status = 9, staging = 10, head = 11;
constexpr uint32_t wt = 0, input = 1, ex = 2, scratch = 3, activation = 19;
constexpr uint32_t src = 5, scales = 6, orders = 7, weighted = 16, final_out = 17;
constexpr uint32_t ready_rows = 27, mask_ready = 3;
constexpr uint32_t maxteam = 4, depth = SEND_DEPTH, bank = BANKS;
constexpr uint32_t local_mask = 1u << 31, remote_mask = 1u << 30, terminal = 0xffffffffu;
constexpr uint32_t armed = 4, start = 5, credits_start = 9, retired = 10;
constexpr uint32_t group_ready = 2, reusable = 4, can_write = 0, returned = 1;
static_assert(rows % 32 == 0 && rows <= 4096 && nr * 16 <= STATUS_BYTES);
constexpr auto xa = TensorAccessorArgs<0>();
constexpr auto ws = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
constexpr auto ep = TensorAccessorArgs<ws.next_compile_time_args_offset()>();
constexpr auto rec = TensorAccessorArgs<ep.next_compile_time_args_offset()>();
constexpr auto partial = TensorAccessorArgs<rec.next_compile_time_args_offset()>();
constexpr auto result = TensorAccessorArgs<partial.next_compile_time_args_offset()>();
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t a) { return reinterpret_cast<Words>(a); }
inline uint32_t tensor(uint32_t i) { return get_common_arg_val<uint32_t>(120 + i); }
inline uint64_t addr(uint32_t i, uint32_t a) {
    const uint32_t xy = get_common_arg_val<uint32_t>(i);
    return get_noc_addr(xy & 255, xy >> 8, a);
}
constexpr bool rolling = bank == 96;
// The two independent 40-row banks use a different release cadence
// from the rolling window. Preserve block order for the latter.
constexpr bool balance_return_queues = NEARBY_RETURN && !rolling && STORED_ROWS == 40;
constexpr uint32_t independent = 24, shared_ready = 6;
constexpr uint32_t row_bits = rolling ? 12 : 11, tile_bits = 27 - row_bits;
constexpr uint32_t local_row_mask = (1u << row_bits) - 1;
// 96 full blocks and 96 eight-row tails form 120 physical blocks.
// Advancing a 96-block window leaves 24 free blocks at its front.
inline uint64_t raw_row(uint32_t epoch, uint32_t row, uint32_t base) {
    if constexpr (rolling) {
        const uint32_t slot = (epoch * bank + row / 32) % 120;
        if (slot < 96) {
            return addr(slot, base + row % 32 * vec);
        }
        const uint32_t extra = (slot - 96) * 32 + row % 32;
        return addr(extra % 96, base + (32 + extra / 96) * vec);
    } else if constexpr (STORED_ROWS > 32) {
        if (row >= 48 * 32) {
            row -= 48 * 32;
            return addr((epoch % 2) * 48 + row % 48, base + (32 + row / 48) * vec);
        }
        return addr((epoch % 2) * 48 + row / 32, base + (row % 32) * vec);
    }
    return addr((epoch % 2) * bank + row / 32, base + (row % 32) * vec);
}

inline uint64_t owner(uint32_t i, uint32_t a) { return addr(ports + i, a); }
inline uint64_t dest(uint32_t i, uint32_t a) { return addr(ports + owners + i, a); }
inline uint64_t dot(uint32_t i, uint32_t a) { return addr(ports + owners + reducers + i, a); }
inline void wait(uint32_t a, uint32_t n = 1) { noc_semaphore_wait_min(ptr(a), n); }
inline void signal(uint32_t i, uint32_t id) { noc_semaphore_inc(addr(i, get_semaphore(id)), 1); }
inline uint32_t permissions() { return get_write_ptr(status) + 3072; }
// In split mode each logical group of four vectors has two candidate pools.
// Bits 8..13 encode which slots used the upper four DRAM banks. Exactly one
// contributor owns each slot, so adding these bits cannot produce a carry.
inline uint32_t page_id(uint32_t page, uint32_t pool) {
    return SPLIT_BANKS ? (page / 4) * 8 + pool * 4 + page % 4 : page;
}
// The two halves use different banks within the same group of four.
// The permutation is bijective on each pair of consecutive pages.
inline uint32_t second_half_page(uint32_t page) { return SPLIT_BANKS ? page ^ 1u : page; }
inline uint32_t ready_word(uint32_t page, uint32_t pool) { return SPLIT_BANKS ? 1u | (pool << (8 + page % 6)) : 1u; }
inline uint32_t counter(uint32_t row) { return get_write_ptr(status) + 16 * (row / reducers); }
inline uint32_t position(uint32_t r) { return r % 4 * 8 + r / 4; }
inline uint32_t pop(uint32_t v) {
    v -= (v >> 1) & 0x55555555u;
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return (((v + (v >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
}
constexpr uint32_t quantum = READY_TILES;
constexpr uint32_t bins = (bank + quantum - 1) / quantum;

// Keep the 96-bin completion table above the port permission mask.
constexpr uint32_t arrival_start = bins <= 64 ? 1024 : 3136;
inline uint32_t arrival(uint32_t g, uint32_t t) {
    return get_write_ptr(status) + arrival_start + 16 * ((g % 2) * bins + t);
}
static_assert(3072 + 16 <= STATUS_BYTES && arrival_start + 32 * bins <= STATUS_BYTES);
static_assert(!rolling || (independent % quantum == 0 && STORED_ROWS == 40));

// The first 6,560 bytes on each reducer may contain one ticket per
// request position. Additional words have separate roles on senders
// (one command per reducer) and reducers (one credit per physical port).
constexpr uint32_t results_ready = 6, result_slots = 12;
inline uint32_t completed() { return get_write_ptr(status) + 6656; }
inline uint32_t drained() { return get_write_ptr(status) + 6672; }
inline uint32_t output_cmd(uint32_t i) { return get_write_ptr(status) + 6720 + 16 * i; }
inline uint32_t final_ptr(uint32_t p) { return get_write_ptr(status) + 6720 + 16 * p; }
inline uint32_t output_credit(uint32_t p) { return get_write_ptr(status) + 6976 + 16 * p; }
static_assert(!NEARBY_RETURN || (reducers == 10 && nr * 16 <= 6656 && STATUS_BYTES >= 7168));
static_assert(rolling || STORED_ROWS == 32 || bank * 32 == 48 * STORED_ROWS);
}  // namespace flow
