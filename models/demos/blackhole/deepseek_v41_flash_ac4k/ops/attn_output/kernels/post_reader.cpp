// SPDX-License-Identifier: Apache-2.0
// Stage X in parallel with WoAB. Each 128-column consumer waits for both
// 64-column tiles of reduced Y, then appends Y to its FP32 matmul operands.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "control.hpp"
#include "residual_values.hpp"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t G = T / 4;
    static_assert(T == 12 || T == 24);
    constexpr uint32_t post_columns = 4;
    constexpr uint32_t control_bytes = get_compile_time_arg_val(1);
    constexpr auto xa = TensorAccessorArgs<2>();
    constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ya.next_compile_time_args_offset()>();
#ifdef AO_ENTRY
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), 10240);
#else
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), 4096);
#endif
    const auto y = TensorAccessor(ya, get_common_arg_val<uint32_t>(1), 2048);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), control_bytes);
    const uint32_t col = get_arg_val<uint32_t>(0);

    Noc noc;
    CircularBuffer block(1), scratch(2);
    constexpr uint32_t x_tiles = post_columns * G;
    block.reserve_back(x_tiles);
    scratch.reserve_back(1);
    const auto base = block.get_write_ptr(), buf = scratch.get_write_ptr();
    noc_async_read(ctrl.get_noc_addr(0), buf, 128);
    noc.async_write_zeros(block, x_tiles * 4096, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    const auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
#ifdef AO_ENTRY
    // The first layer stores one BF16 embedding row per position. Expand its four
    // identical streams only into the local matmul input. The original C_A
    // matrix is consumed without folding its columns or rounding their sum.
    static_assert(128 + T * 256 <= 8192);
    for (uint32_t t = 0; t < T; ++t) {
        if (ao_active(header, t)) {
            noc_async_read_one_packet(x.get_noc_addr(t) + col * 64, buf + 128 + t * 256, post_columns * 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < T; ++t) {
        if (!ao_active(header, t)) {
            continue;
        }
        for (uint32_t j = 0; j < post_columns; ++j) {
            const uint32_t dst = base + (j * G + t / 4) * 4096 + (t & 3) * 256;
            for (uint32_t h = 0; h < 2; ++h) {
                auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + h * 1024);
                const auto* from =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 128 + t * 256 + j * 64 + h * 32);
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t v = from[i];
                    const uint32_t even = v << 16, odd = v & 0xffff0000;
#pragma GCC unroll 4
                    for (uint32_t stream = 0; stream < 4; ++stream) {
                        to[16 * stream + 2 * i] = even;
                        to[16 * stream + 2 * i + 1] = odd;
                    }
                }
            }
        }
    }
#else
    constexpr uint32_t vc = 0;
    // AttnFront stores T rows and four consecutive 5120-wide streams.
    // Form the same four-token operand directly from the native faces.
    for (uint32_t jj = 0; jj < post_columns; ++jj) {
        const uint32_t j = (jj + col / 8) % post_columns;
        for (uint32_t stream = 0; stream < 4; ++stream) {
            const auto addr = x.get_noc_addr(160 * stream + col + j);
            noc_async_read_one_packet_set_state<true>(addr, 64, vc);
            for (uint32_t u = 0; u < T / 6; ++u) {
                if (!header[u]) {
                    continue;
                }
                const uint32_t n = header[4 + u];
                for (uint32_t row = 0; row < 6 && row < n; ++row) {
                    const uint32_t t = 6 * u + row;
                    const uint32_t src = static_cast<uint32_t>(addr) + (t / 16) * 2048 + (t & 15) * 64;
                    const uint32_t dst = base + (j * G + t / 4) * 4096 + (t & 3) * 256 + stream * 64;
                    noc_async_read_one_packet_with_state<true, true>(src, dst, vc);
                    noc_async_read_one_packet_with_state<true, true>(src + 1024, dst + 1024, vc);
                }
            }
        }
    }
#endif
    noc_async_read_barrier();
    // Each worker consumes two reduced 64-column blocks.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 2);
#ifdef SPLIT_REDUCED
    // The writer may now use the last two columns of CB1. It never
    // publishes CB1. One owner advances all pages in compute order.
    auto* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_set(stage, 1);
    stage_reduced<G, 0, 2>(y, col, buf, base, [&]() { block.push_back(1); }, ao_single_slot<T / 6>(header));
    noc_semaphore_wait(stage, 2);
    block.push_back(2 * G);
#else
    stage_reduced<G, 0, post_columns>(y, col, buf, base, [&]() { block.push_back(1); });
#endif
}
