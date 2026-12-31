// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace tp_weights {
constexpr uint32_t pages = get_compile_time_arg_val(0);
constexpr uint32_t workers = 108;
constexpr uint32_t run = get_compile_time_arg_val(1);
constexpr uint32_t slots = (pages + workers - 1) / workers;
constexpr uint32_t total = get_compile_time_arg_val(2);
constexpr uint32_t tile = 1088, block = 9, bytes = block * tile;
constexpr uint32_t ports = 6, directions = 3;
constexpr uint32_t headers = 24576;
static_assert(32 * pages <= headers && pages % 2 == 0 && pages <= 640);
static_assert(pages * block >= total && pages * block < total + 2 * block);

using Word = volatile tt_l1_ptr uint32_t*;
inline Word ptr(uint32_t at) { return reinterpret_cast<Word>(at); }
inline void wait(uint32_t at, uint32_t n = 1) { noc_semaphore_wait_min(ptr(at), n); }
inline uint32_t base() { return get_write_ptr(0); }
inline uint32_t ready(uint32_t step, uint32_t p) { return base() + 32 * (step * (pages / 2) + p / 2); }
inline uint32_t arrived(uint32_t j, uint32_t peer) { return base() + 32 * (j * 8 + peer); }
inline uint32_t buf(uint32_t j, uint32_t peer) { return get_write_ptr(1) + bytes * (j * 8 + peer); }
inline uint32_t axis(uint32_t d) { return d == 0 ? 1u : (d == 1 ? 3u : 4u); }
// Each packet follows the three edges of the logical TP8 cube. First
// transmit our own shard, then relay one direct neighbour per axis.
// The last hop to the opposite vertex rotates over the six links.
inline uint32_t source(uint32_t rank, uint32_t d, uint32_t step) {
    if (step == 0) {
        return rank;
    }
    return rank ^ (step == 1 ? axis((d + 2) % directions) : (6u ^ axis(d)));
}
inline uint64_t addr(uint32_t core, uint32_t offset) {
    const uint32_t xy = get_common_arg_val<uint32_t>(core);
    return get_noc_addr(xy & 255, xy >> 8, offset, 0);
}
inline uint32_t first(uint32_t port, uint32_t step) { return step == 2 ? port : port % 2; }
inline uint32_t stride(uint32_t step) { return step == 2 ? ports : 2; }
}  // namespace tp_weights
