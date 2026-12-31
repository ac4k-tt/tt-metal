// SPDX-License-Identifier: Apache-2.0
#include "diagonal.h"
#include "readout_fanout.h"
#include "valid.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

inline void gate_reader() {
    constexpr uint32_t T = get_compile_time_arg_val(AF_G_CT + 0);
    constexpr uint32_t x0 = get_compile_time_arg_val(AF_G_CT + 1), y0 = get_compile_time_arg_val(AF_G_CT + 2);
    constexpr uint32_t x7 = get_compile_time_arg_val(AF_G_CT + 3);
    constexpr auto pa = TensorAccessorArgs<AF_G_CT + 4>();
    constexpr uint32_t payload = T * gate_stride * sizeof(uint32_t);
    const auto pre = TensorAccessor(pa, get_common_arg_val<uint32_t>(AF_G_ARGS + 0), gate_stride == 4 ? payload : 4096);
    cb_reserve_back(28, 1);
    const uint32_t base = get_write_ptr(28);
    if constexpr (gate_stride == 4) {
        noc_async_read_one_packet(pre.get_noc_addr(0), base, payload);
    } else {
#pragma GCC unroll 24
        for (uint32_t t = 0; t < T; ++t) {
            noc_async_read_one_packet(pre.get_noc_addr(t), base + t * 64, 64);
        }
    }
    noc_async_read_barrier();
    uint32_t flag = get_semaphore(1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), 1);
    uint32_t src = base, length = payload;
    auto publish = [&]([[maybe_unused]] bool rms) {
        auto send = [&](uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
            auto dest = [&](uint32_t addr) { return get_noc_multicast_addr(x, y, x + w - 1, y + h - 1, addr); };
            noc_async_write_multicast(src, dest(src), length, w * h);
            noc_semaphore_set_multicast(flag, dest(flag), w * h);
        };
        send(x0, y0, 4, 4);
        send(x7, y0, 4, 3);
        send(x7 - 1, y0 + 6, 1, 4);
        noc_async_write_barrier();
    };
    publish(false);
    {
        DeviceZoneScopedN("AF_GATE_TX");
    }
    flag = get_semaphore(2);
    cb_reserve_back(13, 1);
    src = get_write_ptr(13);
    length = 4096;
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), 32);
    {
        DeviceZoneScopedN("AF_SS_RX");
    }
    publish(true);
}
