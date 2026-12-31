// SPDX-License-Identifier: Apache-2.0
#include "plan.hpp"

using namespace output_pipe;

void kernel_main() {
    const Position me;
    const uint32_t r = me.r, c = me.c, rank = me.rank;
    constexpr auto as = TensorAccessorArgs<1>();
    constexpr auto bs = TensorAccessorArgs<as.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(as, get_common_arg_val<uint32_t>(ports + cores), tile);
    const auto weight = TensorAccessor(bs, get_common_arg_val<uint32_t>(ports + cores + 1), tile);
    const uint32_t start = get_write_ptr(source_x), matrix = get_write_ptr(source_w);
    const bool home = c == rank;
    for (uint32_t j = 0; j < m * 4; ++j) {
        *word(x_done(j)) = 0;
    }
    for (uint32_t j = 0; j < 8; ++j) {
        *word(w_done(j)) = 0;
    }
    for (uint32_t j = 0; j < n; ++j) {
        *word(y_done(j)) = 0;
    }
    if (home) {
        for (uint32_t j = 0; j < m * hidden; ++j) {
            uint32_t at = r * m * hidden + j;
            noc_async_read<tile>(input.get_noc_addr(at), start + j * tile, tile);
        }
    }
    if (r < 8) {
        for (uint32_t j = 0; j < hidden * 2; ++j) {
            uint32_t at = j / 2 * full + (r ^ rank) * out + c * 2 + j % 2;
            noc_async_read<tile>(weight.get_noc_addr(at), matrix + j * tile, tile);
        }
    }
    noc_async_read_barrier();
    *word(get_semaphore(1)) = 1;
    noc_semaphore_inc(local(0, get_semaphore(0)), 1);
    if (c < 8 && !home) {
        const auto offset = rank ^ c;
        for (uint32_t j = 0; j < 4 * m; ++j) {
            const auto p = j * rows + r;
            wait(x_done(j));
            for (uint32_t d = 0; d < 3; ++d) {
                const uint32_t port = 2 * d + p % 2;
                if (offset == tiled_tp8::axis((d + 2) % 3)) {
                    noc_semaphore_inc(local(port, x_start(1, p)), 1);
                }
                if (offset == (6 ^ tiled_tp8::axis(d)) && (p / 2) % 3 == d) {
                    noc_semaphore_inc(local(port, x_start(2, p)), 1);
                }
            }
        }
    }
    // Each source owns one of the eight K stripes. The consumers
    // reserve X and W independently and advance in identical K order.
    const uint32_t ticket = status() + 1024;
    auto mc = [&](uint32_t p) { return get_noc_multicast_addr(me.col0, me.yy, me.col9, me.yy, p); };
    for (uint32_t b = 0; b < 8; ++b) {
        cb_reserve_back(x, m * hidden);
        noc_semaphore_inc(local(id(r, b), get_semaphore(2)), 1);
        if (c == b) {
            wait(get_semaphore(2), cols);
            const auto dest = get_write_ptr(x);
            for (uint32_t j = 0; j < 4 * m; ++j) {
                noc_async_write_multicast_loopback_src(start + j * chunk, mc(dest + j * chunk), chunk, cols, true);
            }
            *word(ticket) = b + 1;
            noc_semaphore_set_multicast_loopback_src(ticket, mc(get_semaphore(3)), cols);
        }
        wait(get_semaphore(3), b + 1);
        cb_push_back(x, m * hidden);
    }
    noc_async_full_barrier();
}
