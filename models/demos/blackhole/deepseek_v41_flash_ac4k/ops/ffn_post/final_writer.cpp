// SPDX-License-Identifier: Apache-2.0
// Four tokens per worker. Keep the FP32 expansion local until the collapse
// rounds the selected rows to BF16 for the vocabulary and confidence heads.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr auto ca = TensorAccessorArgs<5>();
    constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    const auto comb = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 4096);
    const auto post = TensorAccessor(pa, get_common_arg_val<uint32_t>(1), 4096);
    const auto ctrl = TensorAccessor(ha, get_common_arg_val<uint32_t>(2), 128);
    const auto pre = TensorAccessor(ba, get_common_arg_val<uint32_t>(3), 4096);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(4), 2048);
    const uint32_t t0 = get_arg_val<uint32_t>(0), col = get_arg_val<uint32_t>(1), rot = get_arg_val<uint32_t>(2);

    CircularBuffer a(0), scratch(4), b(5);
    a.reserve_back(1);
    b.reserve_back(1);
    scratch.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    // The published header is disjoint from the coefficient scratch.
    noc_async_read_set_trid(1);
    noc_async_read_one_packet(ctrl.get_noc_addr(1), base + 2048, 32);
    noc_async_read_set_trid(0);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read_one_packet(comb.get_noc_addr(t0 + t), base + t * 512, 256);
        noc_async_read_one_packet(post.get_noc_addr(t0 + t), base + t * 512 + 256, 256);
        noc_async_read_one_packet(pre.get_noc_addr(t0 + t), base + 2112 + t * 64, 64);
    }
    Noc noc;
    noc.async_write_zeros(a, 4096, {.offset_bytes = 0});
    noc.async_write_zeros(b, 4096, {.offset_bytes = 0});
    noc_async_read_barrier_with_trid(1);
    scratch.push_back(1);
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();

    // Draft's header marks all physical rows. The final U rows never
    // reach the logits. The two matrices keep the products in stream order.
    using Words = volatile tt_l1_ptr uint32_t*;
    auto expand = reinterpret_cast<Words>(a.get_write_ptr());
    auto collapse = reinterpret_cast<Words>(b.get_write_ptr());
    for (uint32_t t = 0; t < 4; ++t) {
        auto c = reinterpret_cast<Words>(base + t * 512);
        auto p = reinterpret_cast<Words>(base + 2112 + t * 64);
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t row = (4 * t + j) * 16;
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                expand[row + 4 * t + i] = c[i * 16 + j];
            }
            expand[256 + row + t] = c[64 + 16 * j];
            collapse[t * 16 + 4 * t + j] = p[j];
        }
    }
    a.push_back(1);
    b.push_back(1);

    const uint32_t offset = t0 / 16 * 1024 + t0 % 16 * 32;
    for (uint32_t j = 0; j < n; ++j) {
        cb_wait_front(6, j + 1);
        const uint32_t src = get_read_ptr(6) + 2048 * j;
        const uint64_t page = out.get_noc_addr(col + ((j + rot) % n) * 8) + offset;
        noc_async_write_one_packet(src, page, 128);
        noc_async_write_one_packet(src + 512, page + 512, 128);
    }
    noc_async_write_barrier();
}
