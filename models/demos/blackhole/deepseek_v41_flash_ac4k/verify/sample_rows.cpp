// SPDX-License-Identifier: Apache-2.0
// Dense rows for the existing sampler and drafter. Verify retains its six rows per slot.
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "sample_copy.hpp"

void kernel_main() {
    constexpr uint32_t slots = get_compile_time_arg_val(0);
    constexpr uint32_t n = get_compile_time_arg_val(1);
    constexpr uint32_t ring_size = get_compile_time_arg_val(2);
    constexpr auto ctrl_args = TensorAccessorArgs<3>();
    constexpr auto tap_args = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();
    constexpr auto index_args = TensorAccessorArgs<tap_args.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(0), 128);
    const uint32_t worker = sample_rows::worker();
    cb_reserve_back(2, 1);
    const uint32_t header = get_write_ptr(2);
    noc_async_read(ctrl.get_noc_addr(1), header, 128);
    if (worker < slots * n) {
        noc_async_read(ctrl.get_noc_addr(2), header + 128, 128);
    }
    CircularBuffer tiles(0);
    tiles.reserve_back(sample_rows::tiles);
    Noc noc;
    noc.async_write_zeros(tiles, sample_rows::tiles * 4096, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* h = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(header);
    const uint32_t mask = h[2];
    for (uint32_t i = 0; i < sample_rows::tiles; ++i) {
        const uint32_t col = worker + i * sample_rows::workers;
        const uint32_t tap = col / sample_rows::columns;
        const auto input = TensorAccessor(tap_args, get_common_arg_val<uint32_t>(2 + tap), 4096);
        sample_rows::gather<slots, n>(
            input.get_noc_addr(col % sample_rows::columns), tiles.get_write_ptr() + i * 4096, mask);
    }
    noc_async_read_barrier();
    tiles.push_back(sample_rows::tiles);
    if (worker < slots * n) {
        // One 128-byte page per sampler row. Only columns 0 and 1 carry
        // data. The sentinel must never be sent to the embedding lookup.
        const uint32_t u = worker / n, j = worker % n;
        const bool active = (mask & (1u << u)) != 0;
        const auto* pos = h + 32;
        const uint32_t index = 8 + 6 * u + j;
        const uint32_t address = header + 512;
        auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        row[0] = !active ? 0 : pos[u] && j >= pos[u] ? 129280 : h[index];
        row[1] = active ? pos[index] : 0;
        for (uint32_t col = 2; col < 32; ++col) {
            row[col] = 0;
        }
        const auto dest = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(7 + n), 128);
        noc_async_write(address, dest.get_noc_addr(worker), 128);
    }
    // The release paged writer skips -1. Each worker builds the full
    // vector for one step, before the sampler publishes the compact rows.
    if (worker < n) {
        constexpr uint32_t bytes = slots * n * sizeof(int32_t);
        const auto dst = TensorAccessor(index_args, get_common_arg_val<uint32_t>(7 + worker), bytes);
        const auto* limits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header + 128);
        const auto* pos = limits + 8;
        auto* indices = reinterpret_cast<volatile tt_l1_ptr int32_t*>(header + 256);
        for (uint32_t u = 0; u < slots; ++u) {
            const uint32_t count = limits[u] ? limits[u] : n;
            for (uint32_t j = 0; j < n; ++j) {
                const bool live = j == worker && j < count && (mask & (1u << u));
                indices[u * n + j] = live ? static_cast<int32_t>(pos[6 * u + j] % ring_size) : -1;
            }
        }
        noc_async_write(header + 256, dst.get_noc_addr(0), bytes);
    }
    noc_async_write_barrier();
}
