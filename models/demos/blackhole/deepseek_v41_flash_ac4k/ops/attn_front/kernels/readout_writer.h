// SPDX-License-Identifier: Apache-2.0
#include "residual.h"
#include "diagonal.h"
#include "wa.h"
#include "chunk.h"
#include "valid.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

// The post workers occupy a single contiguous physical row. A worker
// receives AF_POST_GROUPS consecutive four-row partial sums.
inline uint32_t post_x(uint32_t b) { return get_arg_val<uint32_t>(5 + b * 2); }
inline uint32_t post_y([[maybe_unused]] uint32_t b) { return get_arg_val<uint32_t>(6 + b * 2); }

// Relay 1 owns the control word and the compressor release. The
// coefficient fence and source projection are mutually exclusive.
inline void notify_relay() {
    const uint32_t cx = get_arg_val<uint32_t>(3), cy = get_arg_val<uint32_t>(4);
    noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(wa_arrival())), 1);
}

inline void readout_writer(uint32_t k) {
    constexpr uint32_t T = get_compile_time_arg_val(AF_C_CT + 0);
    constexpr bool dram = get_compile_time_arg_val(AF_C_CT + 1);
    constexpr auto xa = TensorAccessorArgs<AF_C_CT + 2>();
    constexpr auto ca = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(AF_C_ARGS + 0), 4096);

    constexpr auto wa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(wa, get_common_arg_val<uint32_t>(AF_C_ARGS + 3), 4096);
    experimental::CB block(20), weights(11), select(15);
    block.reserve_back(20);
    weights.reserve_back(20);
    select.reserve_back(1);
    Noc noc;
    noc.async_write_zeros(select, 4096);
    auto* status = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9));
    noc_semaphore_wait_min(status, 1);
    const uint32_t live = *status - 1;
    noc.write_zeros_l1_barrier();
    const uint32_t z = select.get_write_ptr();
    read_residual<T, dram, 0, 4, false, false>(x, k, block.get_write_ptr(), z, live, (k / 8 + k % 8) % 4);
    noc_async_write_barrier();
    block.push_back(20);
    // Projection and selection share a non-transposed right operand.
    // Use column 24 to collect the squares in the same K order as X.
    auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z);
    for (uint32_t i = 0; i < 32; ++i) {
        ptr[256 + (i / 16) * 512 + (i % 16) * 16 + 8] = 0x3f800000;
    }
    select.push_back(1);
    for (uint32_t stream = 0; stream < 4; ++stream) {
        if (live) {
            for (uint32_t i = 0; i < 5; ++i) {
                const uint32_t tile = stream * 160 + 32 * i + k;
                noc_async_read(w.get_noc_addr(tile), weights.get_write_ptr() + i * 4096, 4096);
            }
            noc_async_read_barrier();
        } else {
            noc.async_write_zeros(weights, 5 * 4096);
            noc.write_zeros_l1_barrier();
        }
        weights.push_back(5);
    }
    constexpr uint32_t groups = T / 4;
    const uint32_t rank = k;
    cb_wait_front(17, 1);
    {
        DeviceZoneScopedN("AF_PARTIAL");
    }
    // Eight workers share one page. Each writes a four-row stripe of both faces.
    const uint32_t offset = get_write_ptr(1) + rank / 8 * 4096 + (rank % 8 / 4) * 2048 + rank % 4 * 256;
    for (uint32_t b = 0; b < groups; ++b) {
        const uint32_t x = post_x(b), y = post_y(b);
        const uint32_t dst = offset + (b % AF_POST_GROUPS) * 4 * 4096;
        const uint32_t src = get_read_ptr(17) + (b / 4) * 2048 + b % 4 * 256;
        noc_async_write_one_packet(src, get_noc_addr(x, y, dst), 256);
        noc_async_write_one_packet(src + 1024, get_noc_addr(x, y, dst + 1024), 256);
    }
    noc_async_write_barrier();
    for (uint32_t b = 0; b < groups; ++b) {
        const uint32_t x = post_x(b), y = post_y(b);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
    }
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
