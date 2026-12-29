// SPDX-License-Identifier: Apache-2.0
// Send the eight Verify K stripes in logical order and select the Prefill routes in L1.
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t mt = get_compile_time_arg_val(0);
constexpr uint32_t factor = get_compile_time_arg_val(1);
constexpr uint32_t cols = 12, block = 20, panels = 8, tile = 2048;
constexpr uint32_t input_col = cols - mt;
constexpr auto xs = TensorAccessorArgs<2>();
constexpr auto ws = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
constexpr auto bs = TensorAccessorArgs<ws.next_compile_time_args_offset()>();
constexpr auto ss = TensorAccessorArgs<bs.next_compile_time_args_offset()>();
constexpr auto is = TensorAccessorArgs<ss.next_compile_time_args_offset()>();
using Words = volatile tt_l1_ptr uint32_t*;
inline Words words(uint32_t address) { return reinterpret_cast<Words>(address); }
inline uint32_t px(uint32_t x) { return get_common_arg_val<uint32_t>(5 + x); }
inline uint32_t py(uint32_t y) { return get_common_arg_val<uint32_t>(17 + y); }
inline uint64_t to(uint32_t x, uint32_t y, uint32_t addr) { return get_noc_addr(px(x), py(y), addr); }
inline void wait(uint32_t sem, uint32_t n = 1) { noc_semaphore_wait_min(words(get_semaphore(sem)), n); }

union Scalar {
    uint32_t bits;
    float value;
};

// Producers do not run the projection. Their local operand buffer serves as
// the source, at the same L1 address as the matching CB on all consumers.
template <bool weight>
void distribute(uint32_t lane) {
    constexpr uint32_t cb = weight ? 1 : 0, peers = weight ? mt : cols;
    constexpr auto spec = []() {
        if constexpr (weight) {
            return ws;
        } else {
            return xs;
        }
    }();
    const auto matrix = TensorAccessor(spec, get_common_arg_val<uint32_t>(cb), tile);
    const uint32_t base = get_write_ptr(cb), ticket = get_write_ptr(9);
    auto addr = [&](uint32_t p) {
        if constexpr (weight) {
            return get_noc_multicast_addr(px(lane), py(0), px(lane), py(mt - 1), p);
        } else {
            // NoC 1 traverses each input row in reverse.
            return get_noc_multicast_addr(px(cols - 1), py(lane), px(0), py(lane), p);
        }
    };
    reset_noc_trid_barrier_counter(0x1fe);
    for (uint32_t step = 0; step < panels; ++step) {
        const uint32_t stripe = weight ? (step + lane) % panels : step;
        noc_async_read_set_trid(stripe + 1);
        if constexpr (weight) {
            // Each bank stores 20 consecutive tiles of the selected expert panel.
            noc_async_read(matrix.get_noc_addr(lane * 160 + stripe), base + stripe * block * tile, block * tile);
        } else {
            for (uint32_t j = 0; j < block; ++j) {
                const uint32_t k = stripe * block + j;
                noc_async_read(matrix.get_noc_addr(lane * 160 + k), base + k * tile, tile);
            }
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t b = 0; b < panels; ++b) {
        noc_async_read_barrier_with_trid(b + 1);
        if (!b) {
            wait(cb, peers);
        }
        const uint32_t p = base + b * block * tile;
        if constexpr (peers == 1) {
            noc_async_write(p, to(lane, 0, p), block * tile);
            noc_async_write_barrier();
            noc_semaphore_inc(to(lane, 0, get_semaphore(3)), 1);
        } else {
            noc_async_write_multicast(p, addr(p), block * tile, peers);
            noc_async_write_barrier();
            *words(ticket) = b + 1;
            noc_semaphore_set_multicast(ticket, addr(get_semaphore(2 + cb)), peers);
            noc_async_writes_flushed();
        }
    }
    noc_async_full_barrier();
}

#ifdef GATE_LOAD
void receive(uint32_t col, uint32_t row) {
    cb_reserve_back(0, 160);
    cb_reserve_back(1, 160);
    noc_semaphore_inc(to(input_col + row, 9, get_semaphore(0)), 1);
    noc_semaphore_inc(to(col, 8, get_semaphore(1)), 1);
    for (uint32_t b = 0; b < panels; ++b) {
        wait(2, b + 1);
        wait(3, b + 1);
        cb_push_back(0, block);
        cb_push_back(1, block);
    }
}
#else
inline void shift_bias(uint32_t col, uint32_t row, uint32_t out) {
    const uint32_t scratch = get_write_ptr(9);
    const float cutoff = Scalar{get_common_arg_val<uint32_t>(27)}.value;
    const uint32_t bias = get_common_arg_val<uint32_t>(2);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, bias + col * 128), scratch, 128);
#ifdef GATE_VISION
    constexpr auto vs = TensorAccessorArgs<is.next_compile_time_args_offset()>();
    constexpr auto ds = TensorAccessorArgs<vs.next_compile_time_args_offset()>();
    const auto vl = TensorAccessor(vs, get_common_arg_val<uint32_t>(28), 4096u);
    const auto delta = TensorAccessor(ds, get_common_arg_val<uint32_t>(29), 4096u);
    noc_async_read(vl.get_noc_addr(row), scratch + 256, 4096);
    noc_async_read(delta.get_noc_addr(col), scratch + 4352, 4096);
#endif
    noc_async_read_barrier();
    const Words data = words(scratch);
    for (uint32_t c = 0; c < 32; ++c) {
        // Match the original FP32 host subtraction before adding the
        // optional image delta. The raw Verify ranking bias stays intact.
        data[c] = Scalar{.value = Scalar{data[c]}.value - cutoff}.bits;
#ifdef GATE_VISION
        const uint32_t pos = (c / 16) * 256 + c % 16;
        const float diff = Scalar{words(scratch + 4352)[pos]}.value;
        data[32 + c] = Scalar{.value = Scalar{data[c]}.value + diff}.bits;
#endif
    }
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t off = (r / 16 * 32 + r % 16) * 16;
        const Words dest = words(out) + off;
        uint32_t base = 0;
#ifdef GATE_VISION
        base = words(scratch + 256)[off] == 0x3f800000u ? 32 : 0;
#endif
        for (uint32_t c = 0; c < 16; ++c) {
            dest[c] = data[base + c];
            dest[256 + c] = data[base + 16 + c];
        }
    }
}

void project_ready(uint32_t x, uint32_t y) {
    cb_reserve_back(4, 1);
    shift_bias(x, y, get_write_ptr(4));
    cb_push_back(4, 1);
    cb_wait_front(5, 1);
    cb_wait_front(6, 1);
    noc_semaphore_inc(to(0, y, get_semaphore(4)), 1);
    if (!x) {
        wait(4, cols);
        for (uint32_t t = 32 * y; t < 32 * (y + 1); ++t) {
            const uint32_t owner = t % 80;
            noc_semaphore_inc(to(owner % 8, owner / 8, get_semaphore(5 + t / 80)), 1);
        }
    }
}
#endif

// Select in ascending expert order, using FP32 ranks for the comparison
// and the corresponding unshifted scores for normalization.
void top6(uint32_t t, uint32_t scratch) {
    const auto score_out = TensorAccessor(ss, get_common_arg_val<uint32_t>(3), 12u);
    const auto index_out = TensorAccessor(is, get_common_arg_val<uint32_t>(4), 12u);
    const uint32_t tile_y = t / 32, line = t % 32;
    const uint32_t roff = (line / 16 * 32 + line % 16) * 64;
    const uint32_t ranks = get_read_ptr(5) + roff, scores = get_read_ptr(6) + roff;
    for (uint32_t j = 0; j < 24; ++j) {
        noc_async_read(to(j / 2, tile_y, ranks + (j % 2) * 1024), scratch + j * 64, 64);
    }
    noc_async_read_barrier();
    uint32_t keys[6] = {}, ids[6] = {};
    for (uint32_t j = 0; j < 384; ++j) {
        const uint32_t b = words(scratch)[j];
        const uint32_t value = b & 0x80000000u ? ~b : b ^ 0x80000000u;
        if (value > keys[5]) {
            uint32_t p = 5;
            while (p && keys[p - 1] < value) {
                keys[p] = keys[p - 1];
                ids[p] = ids[p - 1];
                --p;
            }
            keys[p] = value;
            ids[p] = j;
        }
    }
    for (uint32_t j = 0; j < 6; ++j) {
        noc_async_read(to(ids[j] / 32, tile_y, scores + (ids[j] / 16 % 2) * 1024), scratch + j * 64, 64);
    }
    noc_async_read_barrier();
    auto out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + 384);
    float raw[6], total = 0;
    for (uint32_t i = 0; i < 6; ++i) {
        raw[i] = Scalar{words(scratch)[i * 16 + ids[i] % 16]}.value;
        total += raw[i];
    }
    for (uint32_t i = 0; i < 6; ++i) {
        const Scalar weight{.value = (raw[i] / (total + 1e-20f)) * Scalar{factor}.value};
        out[i] = (weight.bits + 0x7fffu + ((weight.bits >> 16) & 1u)) >> 16;
        out[32 + i] = ids[i];
    }
    noc_async_write(scratch + 384, score_out.get_noc_addr(t), 12);
    noc_async_write(scratch + 448, index_out.get_noc_addr(t), 12);
    noc_async_full_barrier();
}
}  // namespace

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1);
#ifdef GATE_LOAD
    if (y < mt) {
        receive(x, y);
    } else if (y == 8) {
        distribute<true>(x);
    }
    constexpr uint32_t lane = 1;
#else
    if (y == 9 && x >= input_col) {
        distribute<false>(x - input_col);
    } else if (y < mt) {
        project_ready(x, y);
    }
    constexpr uint32_t lane = 0;
#endif
    // Each RISC handles at most one token. The two selectors on a
    // single core use separate scratch buffers.
    const uint32_t t = lane * 80 + y * 8 + x;
    if (x < 8 && t < 32 * mt) {
        wait(5 + lane);
        top6(t, get_write_ptr(7 + lane));
    }
    noc_async_full_barrier();
}
