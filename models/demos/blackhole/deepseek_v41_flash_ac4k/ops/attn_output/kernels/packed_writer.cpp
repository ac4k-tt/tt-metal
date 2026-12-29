// SPDX-License-Identifier: Apache-2.0
// Store each group of four physical positions as a half-tile of four streams per position.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "residual_values.hpp"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t columns = get_compile_time_arg_val(4);
    constexpr uint32_t per_worker = get_compile_time_arg_val(5);
    static_assert((T == 12 || T == 24) && columns == 160 && per_worker == 4);
    constexpr uint32_t groups = T / 4;
    constexpr auto oa = TensorAccessorArgs<7>();
    constexpr auto ca = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto output = TensorAccessor(oa, get_common_arg_val<uint32_t>(0), 4096);
    const auto comb = TensorAccessor(ca, get_common_arg_val<uint32_t>(1), 4096);
    const auto post = TensorAccessor(pa, get_common_arg_val<uint32_t>(2), 4096);
    constexpr auto ya = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto control_args = TensorAccessorArgs<ya.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(control_args, get_common_arg_val<uint32_t>(4), 128);
    cb_reserve_back(5, 1);
    const auto config = get_write_ptr(5);
    noc_async_read(ctrl.get_noc_addr(0), config, 128);
    const uint32_t first = get_arg_val<uint32_t>(0);

    // Reuse the existing FP32 product order: four residual terms then the reduced Y.
    // Populate just the diagonal blocks and their gate columns.
    CircularBuffer a(0);
    Noc noc;
    cb_reserve_back(4, (T + 7) / 8);
    const auto scratch = get_write_ptr(4);
    a.reserve_back(groups);
    for (uint32_t t = 0; t < T; ++t) {
        noc_async_read_one_packet(comb.get_noc_addr(t), scratch + 512 * t, 256);
        noc_async_read_one_packet(post.get_noc_addr(t), scratch + 512 * t + 256, 256);
    }
    noc.async_write_zeros(a, groups * 4096, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(config);
    const uint32_t slot = ao_single_slot<T / 6>(header);
    const AoGroups<groups> live(slot);
    header[0] = slot;
    cb_push_back(5, 1);
    auto* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a.get_write_ptr());
    const auto* terms = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t group = 0; group < groups; ++group) {
        if (!live.contains(group)) {
            // CB0 was cleared above. Restore the untouched groups now,
            // while the TP8 reduction still owns the active positions.
            for (uint32_t j = 0; j < per_worker; ++j) {
                const uint32_t page = (group / 2) * columns + first + j;
                const auto dst = output.get_noc_addr(page) + (group & 1) * 2048;
                noc_async_write_one_packet(a.get_write_ptr() + group * 4096, dst, 2048);
            }
            continue;
        }
        auto* tile = blocks + group * 1024;
        for (uint32_t pos = 0; pos < 4; ++pos) {
            const auto* weights = terms + (group * 4 + pos) * 128;
            for (uint32_t lane = 0; lane < 4; ++lane) {
                auto* row = tile + 16 * (4 * pos + lane);
                for (uint32_t src = 0; src < 4; ++src) {
                    row[4 * pos + src] = weights[16 * src + lane];
                }
                row[256 + pos] = weights[64 + 16 * lane];
            }
        }
    }
    a.push_back(groups);
    // The A operands are now in CB0. Reuse the coefficient scratch
    // for the second 64-column result, entirely within this core.
    const auto y = TensorAccessor(ya, get_common_arg_val<uint32_t>(3), 2048);
    auto* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_wait(stage, 1);
    stage_reduced<groups, 2, 2>(y, first, scratch, get_write_ptr(1), []() {}, slot);
    noc_semaphore_set(stage, 2);
    // The compute worker produces groups in column-major order. Two
    // 1 KiB writes cover four positions in the native [4T,D] tile.
    constexpr uint32_t burst = 4;
    for (uint32_t begin = 0; begin < per_worker * live.count; begin += burst) {
        cb_wait_front(3, burst);
        for (uint32_t i = 0; i < burst; ++i) {
            const uint32_t block = begin + i;
            const uint32_t g = live.first + block % live.count;
            const uint32_t page = (g / 2) * columns + first + block / live.count;
            const auto dst = output.get_noc_addr(page) + (g & 1) * 2048;
            const uint32_t src = get_read_ptr(3) + i * 4096;
            noc_async_write_one_packet(src, dst, 1024);
            noc_async_write_one_packet(src + 1024, dst + 1024, 1024);
        }
        noc_async_writes_flushed();
        cb_pop_front(3, burst);
    }
    noc_async_write_barrier();
}
