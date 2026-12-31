// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

inline void fast_post_writer(uint32_t row_base) {
    DeviceZoneScopedN("QW_ALL");
    constexpr auto pa = TensorAccessorArgs<AF_S_CT + 0>();
    constexpr auto ba = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    const auto pre = TensorAccessor(pa, get_common_arg_val<uint32_t>(AF_S_ARGS + 0), 4096);
    const auto post = TensorAccessor(ba, get_common_arg_val<uint32_t>(AF_S_ARGS + 1), 4096);
    const auto comb = TensorAccessor(ca, get_common_arg_val<uint32_t>(AF_S_ARGS + 2), 4096);

    // One FP32 TILE per coefficient tensor per token. Clear padding and
    // inactive slots on every replay while projection is in flight.
    Noc noc;
    experimental::CB out(7);
    out.reserve_back(12);
    cb_wait_front(18, 1);
    const uint32_t mask = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(18));
    for (uint32_t group = 0; group < AF_POST_GROUPS; ++group) {
        const uint32_t first = row_base + 4 * group;
        const uint32_t live = mask >> (4 * group);
        noc.async_write_zeros(out, 12 * 4096, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
        const bool packed_group = !AF_SKIP_IDLE || (live & 15);
        if (packed_group) {
            cb_wait_front(5, 1);
        }
        {
            DeviceZoneScopedN("QW_gotcomb");
        }
        const auto* packed = packed_group ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5)) : nullptr;
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t src = out.get_write_ptr() + t * 3 * 4096;
            if ((live >> t) & 1u) {
                auto* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                auto* b = a + 1024;
                auto* c = b + 1024;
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
            noc_async_write<4096>(src, pre.get_noc_addr(first + t), 4096);
            noc_async_write<4096>(src + 4096, post.get_noc_addr(first + t), 4096);
            noc_async_write<4096>(src + 8192, comb.get_noc_addr(first + t), 4096);
        }
        noc_async_write_barrier();
        if (packed_group) {
            cb_pop_front(5, 1);
        }
    }
    // In the sparse path UNPACK also consumes CB18. The inactive
    // writer may finish before it, so keep the word until program end.
    cb_pop_front(18, 1);
    {
        DeviceZoneScopedN("AF_POST_DONE");
    }
}
