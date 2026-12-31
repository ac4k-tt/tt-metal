// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "multicast.h"

#define STAMP(i)

void kernel_main() {
    constexpr uint32_t receivers = get_compile_time_arg_val(0);
    constexpr uint32_t rects = get_compile_time_arg_val(1);
    const uint32_t rank = get_arg_val<uint32_t>(0);
#ifdef LM_NORMALIZED_INPUT
    // Draft already performed its own mHC collapse and RMSNorm. Each sender
    // loads its five BF16 tiles once, into the same stripe it multicasts.
    static_assert(receivers > 0);
    constexpr auto ha = TensorAccessorArgs<2>();
    const auto normalized = TensorAccessor(ha, get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t src = get_write_ptr(LM_H) + rank * 5 * 2048;
    for (uint32_t j = 0; j < 5; ++j) {
        noc_async_read(normalized.get_noc_addr(5 * rank + j), src + j * 2048, 2048);
    }
    noc_async_read_barrier();
#elif defined(LM_DRAFT_RMS)
    cb_wait_front(10, 5);
    const uint32_t src = get_read_ptr(10);
#else
    cb_wait_front(LM_GATE, 1);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(LM_GATE))) {
        return;
    }
    cb_reserve_back(2, 1);
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    for (uint32_t i = 0; i < 1024; ++i) {
        ones[i] = 0x3f800000;
    }
    cb_push_back(2, 1);

    STAMP(4);
    cb_wait_front(10, 5);
    const uint32_t src = get_read_ptr(10);
#endif
    STAMP(5);
    DeviceZoneScopedN("LM_send_h");
    if constexpr (receivers == 0) {
        constexpr auto args = TensorAccessorArgs<2>();
        const auto h = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 2048);
        for (uint32_t j = 0; j < 5; ++j) {
            noc_async_write(src + j * 2048, h.get_noc_addr(5 * rank + j), 2048);
        }
        noc_async_write_barrier();
    } else {
        constexpr uint32_t bytes = 5 * 2048;
        const uint32_t dst = get_write_ptr(LM_H) + rank * bytes;
        const uint32_t own_rect = get_arg_val<uint32_t>(1);
        // Keep only the head of each chain on the multicast VC at a time.
#ifdef LM_DRAFT_RMS
        constexpr uint32_t chain = 10;
#else
        constexpr uint32_t chain = 0;
#endif
        const uint32_t position = rank % LM_CHAIN_WIDTH;
        if (position >= LM_CHAIN) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(chain)), 1);
        }
        for (uint32_t i = 0; i < rects; ++i) {
            const uint32_t rect = get_common_arg_val<uint32_t>(1 + i);
            send_rectangle(rect, i == own_rect, src, dst, bytes);
        }
        noc_async_write_barrier();
        STAMP(6);
        // Publish only after all destinations have acknowledged the payload.
        [[maybe_unused]] constexpr uint32_t peers = receivers;
        if (position + LM_CHAIN < LM_CHAIN_WIDTH) {
            const uint32_t next = get_arg_val<uint32_t>(2);
            noc_semaphore_inc(get_noc_addr(next & 255, next >> 8, get_semaphore(chain)), 1);
        }
        const uint32_t notify = get_semaphore(2 + rank / (32 / LM_H_GROUPS));
        for (uint32_t i = 0; i < receivers; ++i) {
            const uint32_t p = get_common_arg_val<uint32_t>(1 + rects + (rank + i) % receivers);
            noc_semaphore_inc(get_noc_addr(p & 255, p >> 8, notify), 1);
        }
        noc_async_atomic_barrier();
    }
#ifndef LM_NORMALIZED_INPUT
    cb_pop_front(10, 5);
#endif
}
