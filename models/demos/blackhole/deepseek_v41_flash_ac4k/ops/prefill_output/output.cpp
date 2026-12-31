// SPDX-License-Identifier: Apache-2.0
#include "plan.hpp"
using namespace output_pipe;
namespace {
inline void announce(uint32_t lane, uint32_t p) {
    for (uint32_t d = 0; d < 3; ++d) {
        if (lane == tiled_tp8::source(d, 0)) {
            noc_semaphore_inc(local(2 * d + p % 2, y_start(0, p)), 1);
        }
        if (lane == tiled_tp8::source(d, 1)) {
            noc_semaphore_inc(local(2 * d + p % 2, y_start(1, p)), 1);
        }
    }
    if (lane == 6) {
        noc_semaphore_inc(local(p % 6, y_start(2, p)), 1);
    }
}
}  // namespace
void kernel_main() {
    const Position me;
    const auto r = me.r, c = me.c, rank = me.rank;
    const auto dst = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(ports + cores), bf);
    const auto ticket = status() + 1088;
    auto mc = [&](uint32_t p) { return get_noc_multicast_addr(me.xx, me.row9, me.xx, me.row0, p); };
    wait(get_semaphore(1));
    for (uint32_t b = 0; b < 8; ++b) {
        const uint32_t src = b ^ rank;
        cb_reserve_back(w, hidden * 2);
        noc_semaphore_inc(local(id(src, c), get_semaphore(4)), 1);
        if (r == src) {
            uint32_t matrix = get_write_ptr(source_w);
            if (r) {
                matrix = get_write_ptr(raw_w);
                for (uint32_t j = 0; j < 8; ++j) {
                    wait(w_done(j));
                }
            }
            wait(get_semaphore(4), rows);
            const uint32_t dest = get_write_ptr(w);
            for (uint32_t j = 0; j < 8; ++j) {
                noc_async_write_multicast_loopback_src(matrix + j * chunk, mc(dest + j * chunk), chunk, rows, true);
            }
            *word(ticket) = b + 1;
            noc_semaphore_set_multicast_loopback_src(ticket, mc(get_semaphore(5)), rows);
        }
        wait(get_semaphore(5), b + 1);
        cb_push_back(w, hidden * 2);
    }
    cb_wait_front(product, 2 * m);
    auto store = [&](uint32_t start, uint32_t addr) {
        for (uint32_t i = 0; i < 2; ++i) {
            noc_async_write<bf>(addr + i * bf, dst.get_noc_addr(start + i), bf);
        }
    };
    for (uint32_t j = 0; j < m; ++j) {
        const uint32_t a = r * m + j;
        const uint32_t lane = (a / n) ^ rank;
        if (lane) {
            announce(lane, (a % n) * cols + c);
        } else {
            store((a % n) * full + rank * out + 2 * c, get_read_ptr(product) + j * packet);
        }
    }
    if (r > 0 && r < 8) {
        for (uint32_t j = 0; j < n; ++j) {
            wait(y_done(j));
            store(j * full + (rank ^ r) * out + 2 * c, get_write_ptr(raw_y) + j * packet);
        }
    }
    noc_async_full_barrier();
    cb_pop_front(product, 2 * m);
}
