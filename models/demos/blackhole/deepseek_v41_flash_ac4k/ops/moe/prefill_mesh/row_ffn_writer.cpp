// SPDX-License-Identifier: Apache-2.0
#include "row_ffn.hpp"

using namespace ffn_row;

void kernel_main() {
    constexpr auto out_spec = TensorAccessorArgs<3>();
#ifdef WRITER_DOWN
    constexpr auto ds = TensorAccessorArgs<out_spec.next_compile_time_args_offset()>();
#endif
    const auto out = TensorAccessor(out_spec, get_common_arg_val<uint32_t>(0), 5120 * 4u);
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2);
    const uint32_t y = get_arg_val<uint32_t>(3);
    // The host orders the endpoints per row. Start at the last worker on
    // NoC 1 and at the first worker on NoC 0.
    auto dest = [&](uint32_t target) { return get_noc_multicast_addr(x1, y, x0, y, target); };
    cb_wait_front(info_cb, 1);
    const Words list = words(get_read_ptr(info_cb));
    const uint32_t issued = list[0], scratch = get_read_ptr(info_cb) + 32;
    if (col >= width) {
        const uint32_t lane = col - width;
        // The X CB is first on all twelve cores. Only the nine consumers
        // reserve and drain it, so this address never moves on a producer.
        const uint32_t x = get_write_ptr(x_cb);
        const uint32_t base = get_read_ptr(tilized_cb);
        uint32_t cursor = 0;
        for (uint32_t i = 0; i < issued; ++i) {
            const uint32_t m = task(list, i).tiles();
            for (uint32_t b = first_block(i, lane); b < blocks; b += helpers) {
                wait(get_semaphore(0), width * ready_tag(i, b));
                const uint32_t slot = (i * blocks + b) % slots;
                // Get every tile before reserving the route. All packets and
                // the closing ready tag have identical destinations.
                cb_wait_front(tilized_cb, m * k_block);
                for (uint32_t t = 0; t < m; ++t) {
                    const uint32_t block = x + (slot * length + t) * k_block * fp8;
                    noc_async_write_multicast(base + cursor * k_block * fp8, dest(block), k_block * fp8, width, true);
                    cursor = (cursor + 1) % (128 / k_block);
                }
                *words(scratch) = ready_tag(i, b);
                noc_semaphore_set_multicast(scratch, dest(get_semaphore(1 + lane)), width);
                noc_async_write_barrier();
                for (uint32_t t = 0; t < m; ++t) {
                    cb_pop_front(tilized_cb, k_block);
                }
            }
        }
        noc_async_write_barrier();
        return;
    }
#ifdef WRITER_DOWN
    const auto down = TensorAccessor(ds, get_common_arg_val<uint32_t>(WRITER_DOWN), fp4);
#endif
    for (uint32_t i = 0; i < issued; ++i) {
        const Job j = task(list, i);
#ifdef WRITER_DOWN
        // Issue the output projection on the opposite NoC while DM1
        // fetches Gate/Up. No computation touches Down until after the
        // ten incoming blocks and the local activation exchange.
        cb_reserve_back(down_cb, 200);
        if (col < 8) {
            const uint32_t buf = get_write_ptr(down_cb);
            for (uint32_t part = 0; part < 5; ++part) {
                const uint32_t page = (j.local_id * 5 + part) * width * 32 + col;
                for (uint32_t k = 0; k < width; ++k) {
                    noc_async_read(down.get_noc_addr(page + 32 * k), buf + (k * columns + 4 * part) * fp4, 4 * fp4);
                }
            }
        }
#endif
        const uint32_t initial = i ? 0 : slots;
        if (!i) {
            cb_reserve_back(x_cb, input_tiles * slots);
        }
        for (uint32_t t = 0; t < initial; ++t) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(4 + t), y, get_semaphore(0)), 1);
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            wait(get_semaphore(1 + source_of(i, b)), ready_tag(i, b));
            cb_push_back(x_cb, input_tiles);
            // The full-ring wait would serialize the next push behind the
            // current block's unpack. Keep one further block visible.
            static_assert(slots >= 2);
            constexpr uint32_t free_slots = slots - 1;
            const uint32_t target = b + free_slots;
            if (b && (target < blocks || i + 1 < issued)) {
                cb_reserve_back(x_cb, input_tiles * free_slots);
                const uint32_t producer = source_of(i, target);
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(4 + producer), y, get_semaphore(0)), 1);
            }
            if (b + 1 == blocks && i + 1 < issued) {
                // Prime the remainder of the next window during activation/Down.
                cb_reserve_back(x_cb, input_tiles * slots);
                for (uint32_t t = free_slots; t < slots; ++t) {
                    const uint32_t producer = source_of(i + 1, t);
                    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(4 + producer), y, get_semaphore(0)), 1);
                }
            }
        }
#ifdef WRITER_DOWN
        noc_async_read_barrier();
        cb_push_back(down_cb, 200);
#endif
        // The activation has a single column per worker, while Down consumes
        // K in pairs. Rotate unicast destinations across senders so that
        // all nine workers avoid targeting the same receiver at once.
        cb_reserve_back(mid_cb, 10 * length);
        cb_wait_front(act_cb, length);
        const uint32_t activated = get_read_ptr(act_cb), mid = get_write_ptr(mid_cb);
        // Worker coordinates follow the row bounds and helper coordinates.
        constexpr uint32_t coords = 4 + helpers;
        auto peer = [&](uint32_t c, uint32_t addr) { return get_noc_addr(get_arg_val<uint32_t>(coords + c), y, addr); };
        auto send_to = [&](uint32_t c) {
            for (uint32_t m = 0; m < j.tiles(); ++m) {
                const uint32_t t = (col / 2) * (2 * length) + m * 2 + col % 2;
                noc_async_write(activated + m * fp8, peer(c, mid + t * fp8), fp8);
            }
        };
        for (uint32_t c = 0; c < width; ++c) {
            send_to((c + col) % width);
        }
        noc_async_write_barrier();
        cb_pop_front(act_cb, length);
        for (uint32_t c = 0; c < width; ++c) {
            noc_semaphore_inc(peer((c + col) % width, get_semaphore(4 + col)), 1);
        }
        for (uint32_t c = 0; c < width; ++c) {
            wait(get_semaphore(4 + c), i + 1);
        }
        cb_push_back(mid_cb, 10 * length);
        if (col < 8) {
            constexpr uint32_t strip = columns * 32 * 4;
            for (uint32_t m = 0; m < j.tiles(); ++m) {
                cb_wait_front(out_cb, columns);
                const uint32_t addr = get_read_ptr(out_cb);
                const uint32_t left = j.count - 32 * m;
                for (uint32_t r = 0; r < 32 && r < left; ++r) {
                    const uint32_t row = j.offset + 32 * m + r;
                    noc_async_write<strip>(addr + r * strip, out.get_noc_addr(row, col * strip), strip);
                }
                noc_async_writes_flushed();
                cb_pop_front(out_cb, columns);
            }
        }
    }
    noc_async_full_barrier();
}
