// SPDX-License-Identifier: Apache-2.0
// Only the first row of the two coefficient tiles is consumed. Emit the
// permutation or per-pair rotation matrix selected by the compute kernel.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"

void kernel_main() {
    [[maybe_unused]] constexpr uint32_t T = get_compile_time_arg_val(0);
    [[maybe_unused]] constexpr bool l1_heads = get_compile_time_arg_val(1);
    constexpr bool broadcast = get_compile_time_arg_val(2) != 0;
    constexpr auto oa = TensorAccessorArgs<3>();
    constexpr auto ca = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
#ifdef TILED_HEADS
    const auto heads = TensorAccessor(oa, get_common_arg_val<uint32_t>(0), 2048);
#else
    const auto heads = TensorAccessor(oa, get_common_arg_val<uint32_t>(0), 1024);
#endif
    constexpr uint32_t table_bytes = 64;
    const auto cos = TensorAccessor(ca, get_common_arg_val<uint32_t>(1), table_bytes);
    const auto neg_sin = TensorAccessor(sa, get_common_arg_val<uint32_t>(2), table_bytes);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t t = worker / 2, half = worker % 2;
    constexpr uint32_t matrix_cb = broadcast ? 6 : 1;
    Noc noc;
    // Both halves of a position use a 64-byte row. Keep the low
    // address bits identical on the source and local 32-byte slices.
    uint32_t cbuf, sbuf;
    const auto read_phase = [&]() {
        cb_reserve_back(2, 1);
        cbuf = get_write_ptr(2) + 32 * half;
        sbuf = cbuf + 128;
        noc_async_read_one_packet(cos.get_noc_addr(t) + 32 * half, cbuf, 32);
        noc_async_read_one_packet(neg_sin.get_noc_addr(t) + 32 * half, sbuf, 32);
    };
    CircularBuffer x(0), matrix(matrix_cb);
    x.reserve_back(1);
    matrix.reserve_back(1);
    noc.async_write_zeros(x, 2048, {.offset_bytes = 0});
    noc.async_write_zeros(matrix, 2048, {.offset_bytes = 0});
    if constexpr (broadcast) {
        cb_reserve_back(1, 1);
        cb_reserve_back(7, 1);
    }
    read_phase();
    noc.write_zeros_l1_barrier();
#ifdef DRAFT_THREE_QUERIES
    constexpr uint32_t users = T / 6;
    const uint32_t page = (t / (3 * users)) * users + t % users;
    const uint32_t index = (t / users % 3) * 8 + 1;
    const uint32_t offset = (index / 16) * 1024 + (index % 16) * 32;
    const uint64_t src = heads.get_noc_addr(16 * page + 14 + half);
    for (uint32_t f = 0; f < 1024; f += 512) {
        // Heads 9..16 straddle the two 16-row faces.
        noc_async_read_one_packet(src + f + offset, x.get_write_ptr() + f + 32, index == 9 ? 224 : 256);
        if (index == 9) {
            noc_async_read_one_packet(src + f + 1024, x.get_write_ptr() + f + 256, 32);
        }
    }
#elif defined(TILED_HEADS)
    // Draft SDPA already produced a tile with KV row 0 and heads 1..8.
    noc_async_read(heads.get_noc_addr(16 * t + 14 + half), x.get_write_ptr(), 2048);
#else
    // The upstream GDDR layout has 32 heads including padding. Stage
    // aligned 64 B pairs before splitting them into L1 face rows.
    if constexpr (!l1_heads)
        cb_reserve_back(3, 1);
    for (uint32_t h = 1; h <= 8; ++h) {
        const auto src = heads.get_noc_addr(h * T + t) + 896 + 64 * half;
        if constexpr (l1_heads) {
            const auto dst = x.get_write_ptr() + 32 * h;
            noc_async_read_one_packet(src, dst, 32);
            noc_async_read_one_packet(src + 32, dst + 512, 32);
        } else {
            noc_async_read_one_packet(src, get_write_ptr(3) + h * 64, 64);
        }
    }
    if constexpr (!l1_heads) {
        noc_async_read_barrier();
        for (uint32_t h = 1; h <= 8; ++h) {
            const auto src = get_noc_addr(get_write_ptr(3) + h * 64);
            const auto dst = x.get_write_ptr() + 32 * h;
            noc_async_read_one_packet(src, dst, 32);
            noc_async_read_one_packet(src + 32, dst + 512, 32);
        }
    }
#endif
    if constexpr (!broadcast) {
        noc_async_read_barrier();
    }
    auto* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(matrix.get_write_ptr());
    const auto* cx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbuf);
    const auto* sx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sbuf);
#pragma GCC unroll 4
    for (uint32_t e = 0; e < 32; e += 2) {
        const uint32_t diagonal = (e / 16) * 384 + (e % 16) * 8 + (e % 16) / 2;
        const uint32_t table = e / 2;
        const uint32_t real = broadcast ? 0 : cx[table];
        const uint32_t imag = broadcast ? 0x3f80u : sx[table];
        a[diagonal] = real | (imag << 16);
        a[diagonal + 8] = (imag ^ 0x8000u) | (real << 16);
    }
    if constexpr (broadcast) {
        noc_async_read_barrier();
        // Preserve the original BF16 bit patterns for the row broadcast.
        auto* dst_c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
        auto* dst_s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7));
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t word = i / 8 * 128 + (i & 7);
            dst_c[word] = uint32_t(cx[i]) * 0x10001u;
            dst_s[word] = uint32_t(sx[i]) * 0x10001u;
        }
        cb_push_back(1, 1);
        cb_push_back(7, 1);
    }
    matrix.push_back(1);
    x.push_back(1);
}
