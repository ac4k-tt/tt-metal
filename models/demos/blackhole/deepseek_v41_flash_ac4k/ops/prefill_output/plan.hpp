// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "route.hpp"

namespace output_pipe {
constexpr uint32_t tokens = get_compile_time_arg_val(0);
constexpr uint32_t m = tokens == 160 ? 4 : 1, n = tokens / 32;
constexpr uint32_t rows = 8 * n / m, cols = 10, ports = 6, parts = 8, cores = cols * rows;
constexpr uint32_t hidden = 32, out = 20, full = 160, tile = 1088, bf = 2048, group = 8;
constexpr uint32_t xp = rows * m * hidden / group, wp = cols * 2 * hidden / group, yp = n * cols;
constexpr uint32_t chunk = group * tile, packet = 2 * bf;
constexpr uint32_t flags = 0, source_x = 1, source_w = 2, raw_w = 3, relay_w = 4, product = 5;
constexpr uint32_t raw_y = 6, relay_y = 7, x = 8, w = 9, packet_in = 10, packet_out = 11;
static_assert((tokens == 32 || tokens == 160) && rows <= 10 && xp <= 160 && wp == 80 && yp <= 50);
using Words = volatile tt_l1_ptr uint32_t*;
inline Words word(uint32_t a) { return reinterpret_cast<Words>(a); }
inline void wait(uint32_t a, uint32_t v = 1) { noc_semaphore_wait_min(word(a), v); }
inline uint32_t status() { return get_write_ptr(flags); }
inline uint32_t x_done(uint32_t j) { return status() + 32 * j; }
inline uint32_t w_done(uint32_t j) { return status() + 512 + 32 * j; }
inline uint32_t y_done(uint32_t j) { return status() + 768 + 32 * j; }
inline uint32_t x_start(uint32_t s, uint32_t p) { return status() + 32 * ((s - 1) * 80 + p / 2); }
inline uint32_t w_start(uint32_t s, uint32_t p) { return status() + 5120 + 32 * (s * 40 + p / 2); }
inline uint32_t y_start(uint32_t s, uint32_t p) { return status() + 12800 + 32 * (s * 25 + p / 2); }
inline uint32_t id(uint32_t r, uint32_t c) { return ports + r * cols + c; }
inline uint32_t x_origin(uint32_t rank, uint32_t d, uint32_t s) {
    return rank ^ (s == 0 ? 0 : s == 1 ? tiled_tp8::axis((d + 2) % 3) : (6 ^ tiled_tp8::axis(d)));
}
inline uint64_t local(uint32_t i, uint32_t p) {
    const auto xy = get_common_arg_val<uint32_t>(i);
    return get_noc_addr(xy & 255, xy >> 8, p);
}
inline uint64_t remote(uint32_t i, uint32_t p) {
    const auto xy = get_common_arg_val<uint32_t>(i);
    return get_noc_addr(xy & 255, xy >> 8, p, 0);
}
struct Position {
    uint32_t r, c, rank, row0, row9, col0, col9, xx, yy;
    Position() :
        r(get_arg_val<uint32_t>(0)),
        c(get_arg_val<uint32_t>(1)),
        rank(get_arg_val<uint32_t>(2)),
        row0(get_arg_val<uint32_t>(3)),
        row9(get_arg_val<uint32_t>(4)),
        col0(get_arg_val<uint32_t>(5)),
        col9(get_arg_val<uint32_t>(6)),
        xx(get_arg_val<uint32_t>(7)),
        yy(get_arg_val<uint32_t>(8)) {}
};
}  // namespace output_pipe
