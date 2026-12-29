// SPDX-License-Identifier: Apache-2.0
// Each WoA/WoB compute worker stays on one bank. Return the two results
// in logical column order before the original consumers access them.
#include "api/dataflow/dataflow_api.h"
#include "columns.hpp"
#include "../kernels/control.hpp"

template <uint32_t mt, typename Input, typename Output>
inline void project(const Input& x, const Output& out, uint32_t slot, uint32_t zero) {
    constexpr uint32_t capacity = get_compile_time_arg_val(0);
    constexpr uint32_t ready_count = get_compile_time_arg_val(1);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t bank = me / 2, lane = me % 2;
    auto peer = [&](uint32_t step, uint32_t ptr) {
        const uint32_t i = 2 + 2 * ((me + step) & 15);
        return get_noc_addr(get_common_arg_val<uint32_t>(i), get_common_arg_val<uint32_t>(i + 1), ptr);
    };

    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), ready_count);
    cb_reserve_back(0, 128 * mt);
    cb_reserve_back(3, 32 * mt);
    for (uint32_t j = 0; j < mt * 5; ++j) {
        const uint32_t page = (j + me) % (mt * 5);
        const uint32_t m = page / 5, segment = page % 5;
        const uint32_t skip = segment == 0 ? 8192 : 0;
        const uint32_t dst = get_write_ptr(0) + m * 65536 + segment * 16384 + skip - 8192;
        noc_async_read(x.get_noc_addr(page) + skip, dst, segment == 0 || segment == 4 ? 8192 : 16384);
    }
    noc_async_read_barrier();
    cb_push_back(0, 128 * mt);

    cb_wait_front(2, 2 * mt);
    // In the full three-tile path one column is packed at a time.
    const auto packed = [](uint32_t m, uint32_t j) { return capacity == 2 ? 2 * m + j : mt * j + m; };
    for (uint32_t step = 0; step < 16; ++step) {
        for (uint32_t m = 0; m < mt; ++m) {
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t n = wo_columns::logical(bank, wo_columns::wo_a(lane, j));
                const uint32_t dst = get_write_ptr(3) + (32 * m + n) * 512;
                noc_async_write_one_packet(get_read_ptr(2) + packed(m, j) * 512, peer(step, dst), 512);
            }
        }
    }
    noc_async_write_barrier();
    const uint32_t join = get_semaphore(0);
    for (uint32_t step = 0; step < 16; ++step) {
        noc_semaphore_inc(peer(step, join), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(join), 16);
    cb_push_back(3, 32 * mt);

    for (uint32_t wave = 0; wave < 5; ++wave) {
        cb_wait_front(4, (wave + 1) * 2 * mt);
        const uint32_t first = wo_columns::logical(bank, wo_columns::wo_b(bank, lane, wave, 0));
        const uint32_t block = first % 20 / 2;
        for (uint32_t j = 0; j < 2; ++j) {
            const auto column = out.get_noc_addr(first + 40 * j);
            if constexpr (mt == 1) {
                // Restore the original six positions before TP reduction.
                // Slot 2 crosses the two 16-row faces.
                const uint32_t src = get_read_ptr(4) + (wave * 2 + j) * 512;
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t live = src + half * 256;
                    const auto dst = column + half * 512;
                    noc_async_write_one_packet(slot == 0 ? live : zero, dst, 192);
                    noc_async_write_one_packet(slot == 1 ? live : zero, dst + 192, 192);
                    if constexpr (capacity == 3) {
                        noc_async_write_one_packet(slot == 2 ? live : zero, dst + 384, 128);
                        noc_async_write_one_packet(slot == 2 ? live + 128 : zero, dst + 1024, 64);
                        noc_async_write_one_packet(slot == 3 ? live : zero, dst + 1088, 192);
                    } else {
                        noc_async_write_one_packet(zero, dst + 384, 128);
                    }
                }
                continue;
            }
            for (uint32_t m = 0; m < mt; ++m) {
                const uint32_t src = get_read_ptr(4) + (wave * 2 * mt + packed(m, j)) * 512;
                const auto dst = column + (m / 2) * 1024 + (m & 1) * 256;
                noc_async_write_one_packet(src, dst, 256);
                noc_async_write_one_packet(src + 256, dst + 512, 256);
            }
        }
        noc_async_write_barrier();
        // Two tiles from distinct TP segments for this 64-column block.
        // Exactly eight workers notify the reducer once per block.
        const uint32_t xy = get_common_arg_val<uint32_t>(34 + block);
        noc_semaphore_inc(get_noc_addr(xy & 65535, xy >> 16, get_semaphore(2)), 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(4, mt * 10);
    cb_pop_front(2, mt * 2);
}

void kernel_main() {
    constexpr uint32_t capacity = get_compile_time_arg_val(0);
    static_assert(capacity == 2 || capacity == 3);
    constexpr uint32_t slots = get_compile_time_arg_val(1) / 12;
    constexpr auto xa = TensorAccessorArgs<2>();
    constexpr auto oa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), 16384);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(1), 2048);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(44), 128);
    // The weight reader runs independently. Publish the tile count to
    // compute before waiting for the 2*T rotation notifications.
    cb_reserve_back(5, 1);
    const uint32_t ptr = get_write_ptr(5);
    noc_async_read(ctrl.get_noc_addr(0), ptr, 128);
    noc_async_read_barrier();
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    const uint32_t slot = ao_single_slot<slots>(header);
    header[0] = slot < slots;
    if (slot < slots) {
        // Compute reads only the first word. The remaining bytes in the
        // private page supply a zero source for the inactive slots.
        for (uint32_t i = 32; i < 80; ++i) {
            header[i] = 0;
        }
        cb_push_back(5, 1);
        project<1>(x, out, slot, ptr + 128);
    } else {
        cb_push_back(5, 1);
        project<capacity>(x, out, 0, 0);
    }
}
