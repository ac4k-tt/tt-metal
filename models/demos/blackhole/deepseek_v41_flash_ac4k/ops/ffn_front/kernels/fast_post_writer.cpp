// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    DeviceZoneScopedN("QW_ALL");
    constexpr auto pa = TensorAccessorArgs<0>();
    constexpr auto ba = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    const auto pre = TensorAccessor(pa, get_common_arg_val<uint32_t>(0), 4096);
    const auto post = TensorAccessor(ba, get_common_arg_val<uint32_t>(1), 4096);
    const auto comb = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), 4096);
    const uint32_t first = get_arg_val<uint32_t>(0);

    // Each token uses 64 bytes for pre and 256 bytes each for post
    // and comb. The remaining DRAM padding was zeroed at setup.
    Noc noc;
    experimental::CB out(7);
    out.reserve_back(1);
    noc.async_write_zeros(out, 4096, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    cb_wait_front(18, 1);
    const uint32_t live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(18));
    cb_wait_front(5, 1);
    {
        DeviceZoneScopedN("QW_gotcomb");
    }
    const auto* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t src = out.get_write_ptr() + t * 576;
        if ((live >> t) & 1u) {
            auto* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            auto* b = a + 16;
            auto* c = b + 64;
            // The three pairs of vectors hold C[:,0:2], C[:,2:4] and
            // pre/post. Each of four subvectors is one old stream.
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t lane = i * 16 + 2 * t;
                a[i] = packed[128 + lane];
                b[i * 16] = packed[128 + lane + 1];
#pragma GCC unroll 4
                for (uint32_t j = 0; j < 4; ++j) {
                    c[i * 16 + j] = packed[(j >> 1) * 64 + lane + (j & 1)];
                }
            }
        }
    }
#pragma GCC unroll 4
    for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t src = out.get_write_ptr() + t * 576;
        noc_async_write_one_packet(src, pre.get_noc_addr(first + t), 64);
        noc_async_write_one_packet(src + 64, post.get_noc_addr(first + t), 256);
        noc_async_write_one_packet(src + 320, comb.get_noc_addr(first + t), 256);
    }
    noc_async_write_barrier();
    cb_pop_front(5, 1);
    cb_pop_front(18, 1);
    {
        DeviceZoneScopedN("FFN_POST_DONE");
    }
}
