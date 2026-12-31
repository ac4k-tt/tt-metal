// SPDX-License-Identifier: Apache-2.0
// Each 5,504-byte token starts with a 64-byte routing header and has
// five strips of 1,024 BFP8_B values. Reorder the two packed exponents
// and the 32 mantissas per tile row without any numerical conversion.
#include "api/dataflow/dataflow_api.h"
namespace {
using Words = volatile tt_l1_ptr uint32_t*;
constexpr uint32_t workers = 2 * get_compile_time_arg_val(0);
constexpr uint32_t pages = 32, tile = 1088, step = pages * tile;
inline Words words(uint32_t a) { return reinterpret_cast<Words>(a); }

// Write four exponents for the left and right 16-column faces at once.
// Both halves of a row stay in registers between the load and store.
inline void convert(uint32_t rows, uint32_t tiled) {
    for (uint32_t t = 0; t < 32; t++) {
        for (uint32_t f = 0; f < 2; f++) {
            for (uint32_t q = 0; q < 16; q += 4) {
                uint32_t even = 0, odd = 0;
#pragma GCC unroll 4
                for (uint32_t b = 0; b < 4; b++) {
                    const uint32_t r = f * 16 + q + b, src = rows + r * tile;
                    const uint32_t pair = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src)[t];
                    const auto* x = words(src + 64 + t * 32);
                    auto* y = words(tiled + t * tile + 64 + 512 * f + (q + b) * 16);
                    const uint32_t v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
                    const uint32_t v4 = x[4], v5 = x[5], v6 = x[6], v7 = x[7];
                    even |= (pair & 255) << (b * 8);
                    odd |= (pair >> 8) << (b * 8);
                    y[0] = v0;
                    y[1] = v1;
                    y[2] = v2;
                    y[3] = v3;
                    y[64] = v4;
                    y[65] = v5;
                    y[66] = v6;
                    y[67] = v7;
                }
                auto* exp = words(tiled + t * tile + 32 * f + q);
                exp[0] = even;
                exp[4] = odd;
            }
        }
    }
}
}  // namespace
void kernel_main() {
    constexpr auto xs = TensorAccessorArgs<1>();
    constexpr auto ns = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto ps = TensorAccessorArgs<ns.next_compile_time_args_offset()>();
    constexpr auto ys = TensorAccessorArgs<ps.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), 5504u);
    const auto cnt = TensorAccessor(ns, get_common_arg_val<uint32_t>(1), 64u);
    const auto ids = TensorAccessor(ps, get_common_arg_val<uint32_t>(2), 128u);
    const auto out = TensorAccessor(ys, get_common_arg_val<uint32_t>(3), tile);
    constexpr uint32_t slots = 2;
    const uint32_t base = get_write_ptr(SIDE), index = base + 64;
    const uint32_t raw = index + slots * 128, tiled = raw + slots * step;
    const uint32_t start = get_arg_val<uint32_t>(0) + SIDE * (workers / 2);
    noc_async_read_page(0, cnt, base);
    noc_async_read_barrier();
    const uint32_t limit = (*words(base)) * 5;
    if (start >= limit) {
        return;
    }
    auto issue = [&](uint32_t j, uint32_t pos) {
        const auto* rid = words(index + pos * 128);
        for (uint32_t r = 0; r < 32; r++) {
            noc_async_read<tile>(src.get_noc_addr(rid[r], 64 + (j % 5) * tile), raw + pos * step + r * tile, tile);
        }
    };
    // Fetch the first block. On each subsequent pass overlap the next
    // block read and the previous tile writes with the local conversion.
    noc_async_read_page(start / 5, ids, index);
    noc_async_read_barrier();
    issue(start, 0);
    uint32_t pos = 0;
    for (uint32_t j = start; j < limit; j += workers) {
        if (j + workers < limit) {
            noc_async_read_page((j + workers) / 5, ids, index + (pos ^ 1) * 128);
        }
        noc_async_read_barrier();
        if (j + workers < limit) {
            issue(j + workers, pos ^ 1);
        }
        const uint32_t dst = tiled + pos * step;
        convert(raw + pos * step, dst);
        noc_async_write_barrier();
        for (uint32_t t = 0; t < 32; t++) {
            noc_async_write<tile>(dst + t * tile, out.get_noc_addr(j * 32 + t), tile);
        }
        pos ^= 1;
    }
    noc_async_full_barrier();
}
