// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    [[maybe_unused]] constexpr uint32_t packed = get_tile_size(16);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto output = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t first = get_arg_val<uint32_t>(0);
#ifdef PUBLISH_ETP_STRIPE
    // Ordered (end tile, destination NoC XY, semaphore) for the first packet
    // and the remainder. Only stream consumers in the same program use these.
    const uint32_t events = get_arg_val<uint32_t>(1);
    uint32_t published = 0;
#endif
#ifndef MOE_WINDOW_ARG
    cb_reserve_back(3, 1);
    const uint32_t zeros = get_write_ptr(3);
    auto* empty = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros);
    for (uint32_t i = 0; i < 1024 / 4; ++i) {
        empty[i] = 0;
    }
#endif
#ifndef STREAM_Y_WRITES
    cb_wait_front(16, tiles);
    const uint32_t base = get_read_ptr(16);
#endif
    for (uint32_t j = 0; j < tiles; ++j) {
        const auto dst = output.get_noc_addr(first + j);
#ifdef STREAM_Y_WRITES
        cb_wait_front(16, 1);
        const uint32_t tile = get_read_ptr(16);
#else
        const uint32_t tile = base + j * packed;
#endif
#ifdef DRAFT_ROWS
        noc_async_write(tile, dst, 1024);
        for (uint32_t face = 2; face < 4; ++face) {
            noc_async_write(tile + face * 512, dst + face * 512, 128);
            noc_async_write(zeros, dst + face * 512 + 128, 384);
        }
#elif defined(MOE_WINDOW_ARG)
        // The joined collective reads this compact page at the original tile stride.
        noc_async_write(tile, dst, packed);
#else
        // TensorAccessor keeps the ordinary 32-row tile stride in DRAM, including
        // zero padding if the caller supplied arbitrary bits in shared's padded rows.
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_write(tile + 512 * face, dst + 512 * face, 384);
            noc_async_write(zeros, dst + 512 * face + 384, 128);
        }
        noc_async_write(zeros, dst + 1024, 1024);
#endif
#ifdef PUBLISH_ETP_STRIPE
        while (published < events && get_arg_val<uint32_t>(2 + 3 * published) == j + 1) {
            noc_async_write_barrier();
            const uint32_t dest = get_arg_val<uint32_t>(3 + 3 * published);
            const uint32_t id = get_arg_val<uint32_t>(4 + 3 * published);
            noc_semaphore_inc(get_noc_addr(dest & 255, dest >> 8, get_semaphore(id)), 1);
            ++published;
        }
#endif
#ifdef STREAM_Y_WRITES
        // The tile may be reused as soon as its local source bytes have left this core.
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
#endif
    }
    noc_async_write_barrier();
#ifdef PUBLISH_ETP_STRIPE
    noc_async_atomic_barrier();
#endif
#ifndef STREAM_Y_WRITES
    cb_pop_front(16, tiles);
#endif
}
