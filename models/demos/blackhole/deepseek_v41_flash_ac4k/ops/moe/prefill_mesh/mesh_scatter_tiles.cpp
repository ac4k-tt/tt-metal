// SPDX-License-Identifier: Apache-2.0
#include "mesh_scatter.hpp"

using namespace scatter32;

namespace {
constexpr uint32_t plane = 20;
constexpr uint32_t x_tiles = 8;
constexpr uint32_t tile = 1088;
constexpr uint32_t runs = space;
// For resident X there is no peer plan to wait for. Recycle one
// source's metadata after NoC has consumed the outgoing writes.
constexpr uint32_t tmp = runs + 32 * 6 * 64;
constexpr uint32_t index_tmp = tmp;
constexpr uint32_t weight_tmp = tmp + 32 * 64;
static_assert(weight_tmp + 32 * 64 <= 34 * packet);
inline uint32_t routes(uint32_t d, uint32_t r) { return local(d) + x_tiles * tile + 32 * r; }
}  // namespace

// One worker per 32-token strip and 256 hidden columns. Transfer the
// expert-input BFP8_B representation with a single extra tile of routing.
// The 20 workers for one strip share row assignments via local NoC writes.
void kernel_main() {
    constexpr auto x_spec = TensorAccessorArgs<1>();
    constexpr auto ids_spec = TensorAccessorArgs<x_spec.next_compile_time_args_offset()>();
    constexpr auto score_spec = TensorAccessorArgs<ids_spec.next_compile_time_args_offset()>();
    constexpr auto out_spec = TensorAccessorArgs<score_spec.next_compile_time_args_offset()>();
    constexpr auto meta_spec = TensorAccessorArgs<out_spec.next_compile_time_args_offset()>();
    constexpr auto all_ids_spec = TensorAccessorArgs<meta_spec.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_spec, get_arg_val<uint32_t>(0), 2048u);
    const auto ids = TensorAccessor(ids_spec, get_arg_val<uint32_t>(1));
    const auto score = TensorAccessor(score_spec, get_arg_val<uint32_t>(2));
    const auto meta = TensorAccessor(meta_spec, get_arg_val<uint32_t>(4), 2048u);
    const auto all_ids = TensorAccessor(all_ids_spec, get_arg_val<uint32_t>(5), 2048u);
    const uint32_t rank = get_arg_val<uint32_t>(7), w = get_arg_val<uint32_t>(8);
    const uint32_t commands = get_arg_val<uint32_t>(9), home = 0;
    auto slot = [](uint32_t d) { return d; };
    const uint32_t first = (rank / 8) * experts;
    const uint32_t k = w % plane, token_base = w / plane * 32;
    const uint32_t scratch = base() + tmp;
    cb_reserve_back(0, 32 * 9);
    for (uint32_t i = 0; i < entries; ++i) {
        *words(arrival(i)) = 0;
    }
    for (uint32_t e = 0; e < experts; ++e) {
        words(base() + hist)[e] = 0;
    }
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = live_rows(base() + runs);
#endif
    cb_reserve_back(11, x_tiles);
    for (uint32_t t = 0; t < x_tiles; ++t) {
        noc_async_read(x.get_noc_addr(w * x_tiles + t), get_write_ptr(11) + t * 2048, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(11, x_tiles);
    for (uint32_t r = 0; r < 32; ++r) {
        noc_async_read(ids.get_noc_addr(token_base + r), scratch + r * 128, route_bytes);
        noc_async_read(score.get_noc_addr(token_base + r), scratch + r * 128 + 64, route_bytes);
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < 32; ++r) {
        const auto record = words(routes(home, r));
        for (uint32_t j = 0; j < 3; ++j) {
#ifdef PREFILL_LENGTH_WORD
            if (rank * own + token_base + r >= valid) {
                record[j] = 0xffffffffu;
                record[4 + j] = 0;
                continue;
            }
#endif
            record[j] = words(scratch + r * 128)[j];
            record[4 + j] = words(scratch + r * 128 + 64)[j];
        }
    }
    cb_wait_front(12, x_tiles);
    noc_async_write(get_read_ptr(12), get_noc_addr(local(home)), x_tiles * tile);
    noc_async_write_barrier();
    cb_pop_front(12, x_tiles);
    noc_semaphore_inc(addr(0, get_semaphore(0)), 1);
    auto consume = [&](uint32_t from) { wait(arrival(from)); };
    for (uint32_t c = 0; c < commands; ++c) {
        const uint32_t code = get_arg_val<uint32_t>(10 + c);
        const uint32_t port = code & 7, from = code >> 3;
#ifdef PREFILL_LENGTH_WORD
        if (!live_packet(valid, from, w)) continue;
#endif
        consume(from);
        noc_semaphore_inc(addr(port, ready(w, from)), 1);
    }
    for (uint32_t d = 1; d < 32; ++d) {
#ifdef PREFILL_LENGTH_WORD
        if (!live_packet(valid, d, w)) {
            // No prefix or expert may reference the unused X packet.
            // Emit empty IDs into both the histogram and the row map.
            for (uint32_t r = 0; r < 32; ++r) {
                for (uint32_t j = 0; j < 3; ++j) words(routes(d, r))[j] = 0xffffffffu;
            }
            continue;
        }
#endif
        consume(slot(d));
    }
    cb_push_back(0, 32 * 9);
    for (uint32_t d = k; d < 32; d += plane) {
        for (uint32_t r = 0; r < 32; ++r) {
            const auto* picks = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(routes(slot(d), r));
            for (uint32_t s = 0; s < 6; ++s) {
                const uint32_t e = picks[s] - first;
                if (e < experts) {
                    ++words(base() + hist)[e];
                }
            }
        }
    }
    for (uint32_t p = 0; p < planners; ++p) {
        noc_semaphore_inc(planner(p, get_semaphore(1)), 1);
    }
    wait(get_semaphore(2), planners);
    for (uint32_t d = k; d < 32; d += plane) {
        const uint32_t source = origin(rank, d);
        uint32_t nr = 0;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t temp = 64 * r;
            const uint32_t index = base() + index_tmp + temp;
            const uint32_t weight = index + 24;
            for (uint32_t i = 9; i < 16; ++i) {
                words(index)[i] = 0;
            }
            const auto* route = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(routes(slot(d), r));
            auto* prob = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(weight);
            for (uint32_t s = 0; s < 6; ++s) {
                const uint32_t e = route[s] - first;
                if (e < experts) {
                    const uint32_t row = words(base() + cursors)[e]++;
                    words(index)[s] = row;
                    prob[s] = route[8 + s];
                    // Retain one copy of X for all six experts. The FFN reads
                    // the source from the packet owner, indexed by this map.
                    const uint32_t addr = base() + runs + nr++ * 64;
                    *words(addr) = (w / plane * 32 + slot(d)) * 32 + r;
                    noc_async_write(addr, meta.get_noc_addr(row / 32, row % 32 * 64), 4);
                } else {
                    words(index)[s] = 0xffffffffu;
                    prob[s] = 0;
                }
            }
        }
        noc_async_write(base() + index_tmp, all_ids.get_noc_addr((source * own + token_base) / 32), 2048);
        noc_async_writes_flushed();
    }
#if defined(SPREAD_LONG)
    // The output CB has 27 packets. Drain the first five to the spare
    // port/planner cores before the final five reuse those same pages.
    static_assert(own == 160 && workers == 100);
    constexpr uint32_t transfer = 160 * 512;
    cb_wait_front(16, 160);
    const uint32_t backup = get_arg_val<uint32_t>(3) + w / plane * transfer;
    noc_async_write(get_read_ptr(16), addr(w % plane, backup), transfer);
    noc_async_write_barrier();
    cb_pop_front(16, 160);
    cb_wait_front(16, 704);
    cb_pop_front(16, 704);
    cb_wait_front(16, 160);
    cb_pop_front(16, 160);
#elif !defined(DISTRIBUTE_X)
    cb_wait_front(16, 1024);
    cb_pop_front(16, 1024);
#endif
    noc_async_full_barrier();
}
