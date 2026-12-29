// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "torus_drain.hpp"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    constexpr uint32_t chunk = get_compile_time_arg_val(0);
    constexpr auto spec = TensorAccessorArgs<1>();
    constexpr auto out_spec = TensorAccessorArgs<spec.next_compile_time_args_offset()>();
    constexpr uint32_t page_bytes = 2048;
    constexpr uint32_t packed = get_tile_size(0);
    auto input = TensorAccessor(spec, get_arg_val<uint32_t>(0), page_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t tiles = get_arg_val<uint32_t>(2);
    // Launch the first Fabric packet as soon as its source words arrive.
    // The writer and FPU may consume that packet during the remaining NoC reads.
    auto* input_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    // Give UNPACK the three arrival counters before starting the L1 reads.
    cb_reserve_back(10, 1);
    auto* counters = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(10));
    for (uint32_t stage = 0; stage < 3; ++stage) {
        counters[stage] = get_semaphore(stage);
    }
    cb_push_back(10, 1);
#if !defined(MOE_WINDOW_ARG) && !defined(TWO_WINDOWS)
    cb_reserve_back(9, 1);
    const uint32_t zero = get_write_ptr(9);
    for (uint32_t pos = 0; pos < packed; pos += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero + pos, MEM_ZEROS_SIZE);
    }
#endif
    const uint32_t first_batch = 1 + (tiles - 1) % chunk;
    for (uint32_t offset = 0; offset < tiles;) {
        const uint32_t pages = offset == 0 ? first_batch : tiles - offset;
#ifdef ETP_WAIT_TAIL
        const uint32_t batch = offset == 0 ? 0 : 1;
        auto* fence = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6 + batch));
        noc_semaphore_wait_min(fence, get_arg_val<uint32_t>(10 + batch));
#endif
        cb_reserve_back(0, pages);
        const uint32_t dest = get_write_ptr(0);
        for (uint32_t i = 0; i < pages; ++i) {
            noc_async_read(input.get_noc_addr(first + offset + i), dest + i * packed, packed);
        }
        noc_async_read_barrier();
        cb_push_back(0, pages);
        offset += pages;
        noc_semaphore_set(input_ready, offset);
    }
#if !defined(MOE_WINDOW_ARG) && !defined(TWO_WINDOWS)
    cb_push_back(9, 1);
#endif
    auto output = TensorAccessor(out_spec, get_arg_val<uint32_t>(3), page_bytes);
    const uint32_t first_output = get_arg_val<uint32_t>(4);
    const uint32_t next_x = get_arg_val<uint32_t>(5), next_y = get_arg_val<uint32_t>(6);
    for (uint32_t stage = 0; stage < 3; ++stage) {
        const uint32_t count = get_arg_val<uint32_t>(7 + stage);
        // Put the partial packet first. The stripe uses the same bytes and packet count,
        // and its leading pages can enter the next reduction round earlier.
        const uint32_t first_packet = 1 + (count - 1) % chunk;
        for (uint32_t packet = 0, offset = 0; offset < count; ++packet) {
            const uint32_t pages = packet == 0 ? first_packet : chunk;
            drain_torus_tiles(output, first_output, stage, offset, pages, next_x, next_y);
            offset += pages;
        }
    }
    noc_async_write_barrier();
    cb_pop_front(8, get_arg_val<uint32_t>(9));
    noc_async_atomic_barrier();
}
