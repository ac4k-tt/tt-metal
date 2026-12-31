// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Derived from mhc_cn_reader. Eight tokens' four streams form one tile,
// keeping each token in its physical slot even when earlier slots are idle.
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "multicast.h"
#include "slots.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

static inline uint32_t row_word(uint32_t r) { return (r >> 4) * 512 + (r & 15) * 16; }

#define STAMP(i)

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    constexpr bool packed = get_compile_time_arg_val(2) == 1;
    constexpr bool dense = get_compile_time_arg_val(2) == 2;
    constexpr auto xa = TensorAccessorArgs<3>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto wa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr uint32_t G = (T + 7) / 8, tile = 4096;
    static_assert(T == 12 || T == 24);

    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t first = rank * 5;
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), tile);
    const auto pre = TensorAccessor(pa, get_common_arg_val<uint32_t>(1), tile);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), width);
    const auto gamma = TensorAccessor(wa, get_common_arg_val<uint32_t>(3), tile);

    Noc noc;
    experimental::CB a(0), streams(1), partial(5), weights(7), scratch(12), slots(13);
    STAMP(0);
    scratch.reserve_back(1);
    a.reserve_back(G);
    streams.reserve_back(5 * G);
    weights.reserve_back(5);
    slots.reserve_back(1);
    const uint32_t base = scratch.get_write_ptr();
    const uint32_t slot_base = slots.get_write_ptr();
    auto* coeffs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    constexpr uint32_t control_offset = 0;
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + control_offset);
    {
        DeviceZoneScopedN("LM_load_x");
        constexpr bool fetch_header = true;
        if (fetch_header) {
            noc_async_read(ctrl.get_noc_addr(1), base + control_offset, 32);
        }
        noc.async_write_zeros(a, G * tile, {.offset_bytes = 0});
        if constexpr (T == 12) {
            // The right faces receive no data in the two-slot graph.
            noc.async_write_zeros(slots, 1024, {.offset_bytes = 1024});
            noc.async_write_zeros(slots, 1024, {.offset_bytes = 3072});
        }
        noc_async_read_barrier();
        const uint32_t valid = lm_valid_rows<T>(header);
        cb_reserve_back(LM_GATE, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(LM_GATE)) = valid;
        cb_push_back(LM_GATE, 1);
        if (!valid) {
            noc.write_zeros_l1_barrier();
            return;
        }
        for (uint32_t t = 0; t < T; ++t) {
            if (valid & (1u << t)) {
                noc_async_read(pre.get_noc_addr(t), base + t * 64, 64);
            }
        }
        for (uint32_t j = 0; j < 5; ++j) {
            const uint64_t wg = gamma.get_noc_addr(first + j);
            const uint32_t wr = weights.get_write_ptr() + j * tile;
            noc_async_read(wg, wr, 64);
            noc_async_read(wg + 1024, wr + 1024, 64);
        }
        for (uint32_t j = 0; j < 5; ++j) {
            for (uint32_t t = 0; t < G * 8; ++t) {
                const uint32_t offset = (j * G + t / 8) * tile + row_word(4 * (t % 8)) * 4;
                [[maybe_unused]] const uint32_t dst = streams.get_write_ptr() + offset;
                if constexpr (dense) {
                    // FFNPost's [1,1,4T,D] layout places eight tokens in one tile.
                    // For a mixed group read only valid rows and explicitly zero the rest.
                    if ((t & 7) == 0 && ((valid >> t) & 255) == 255) {
                        noc_async_read_one_packet(x.get_noc_addr((t / 8) * 160 + first + j), dst, tile);
                        t += 7;
                        continue;
                    }
                }
                if (!(valid & (1u << t))) {
                    // Zero the stream as well as its coefficient. Invalid
                    // NaNs would contaminate other rows through 0 * NaN.
                    noc.async_write_zeros(streams, 256, {.offset_bytes = offset});
                    noc.async_write_zeros(streams, 256, {.offset_bytes = offset + 1024});
                } else if constexpr (!packed) {
                    const uint64_t src = dense ? x.get_noc_addr(t / 8 * 160 + first + j) + row_word(4 * (t % 8)) * 4
                                               : x.get_noc_addr(t * 160 + first + j);
                    noc_async_read(src, dst, 256);
                    noc_async_read(src + 1024, dst + 1024, 256);
                }
            }
            if constexpr (packed) {
                // Traverse a whole source tile per stream. All live row fragments
                // target the same bank, so set the NoC endpoint once per tile.
                for (uint32_t s = 0; s < 4; ++s) {
                    const uint64_t page = x.get_noc_addr(s * 160 + first + j);
                    noc_async_read_one_packet_set_state(page, 64);
                    for (uint32_t t = 0; t < T; ++t) {
                        if (valid & (1u << t)) {
                            const uint32_t src = static_cast<uint32_t>(page) + row_word(t) * 4;
                            const uint32_t dst =
                                streams.get_write_ptr() + (j * G + t / 8) * tile + row_word(4 * (t % 8)) * 4 + s * 64;
                            noc_async_read_one_packet_with_state(src, dst);
                            noc_async_read_one_packet_with_state(src + 1024, dst + 1024);
                        }
                    }
                }
            }
        }
        noc.write_zeros_l1_barrier();
        noc_async_read_barrier();
        auto* coeff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a.get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            if (!(valid & (1u << t))) {
                continue;
            }
            auto* row = coeff + (t / 8) * 1024 + row_word(t) + (t % 8 / 4) * 256 + 4 * (t % 4);
            for (uint32_t s = 0; s < 4; ++s) {
                row[s] = coeffs[t * 16 + s];
            }
        }
        STAMP(1);
        a.push_back(G);
        streams.push_back(5 * G);
        weights.push_back(5);
    }

    partial.wait_front(1);
    STAMP(2);
    DeviceZoneScopedN("LM_rms_exchange");
    auto* sums = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(partial.get_read_ptr());
    const uint32_t src = slot_base + row_word(rank) * 4;
    auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    // Each sender is the sole writer of its row. Only physical token
    // columns are read from the partial-sum tile, the rest are zero.
#pragma GCC unroll 16
    for (uint32_t t = 0; t < 16; ++t) {
        row[t] = t < T ? sums[row_word(t)] : 0;
    }
    if constexpr (T > 16) {
#pragma GCC unroll 16
        for (uint32_t t = 16; t < 32; ++t) {
            row[256 + t - 16] = t < T ? sums[row_word(t)] : 0;
        }
    }
    partial.pop_front(1);
    for (uint32_t d = 1; d < 32; ++d) {
        const uint32_t peer = 4 + 2 * ((rank + d) % 32);
        const uint64_t dst =
            get_noc_addr(get_common_arg_val<uint32_t>(peer), get_common_arg_val<uint32_t>(peer + 1), src);
        noc_async_write_one_packet(src, dst, 64);
        if constexpr (T > 16) {
            noc_async_write_one_packet(src + 1024, dst + 1024, 64);
        }
    }
    noc_async_write_barrier();
    for (uint32_t d = 1; d < 32; ++d) {
        const uint32_t peer = 4 + 2 * ((rank + d) % 32);
        noc_semaphore_inc(
            get_noc_addr(get_common_arg_val<uint32_t>(peer), get_common_arg_val<uint32_t>(peer + 1), get_semaphore(1)),
            1);
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 31);
    STAMP(3);
    slots.push_back(1);
    noc_async_atomic_barrier();
}
