// SPDX-License-Identifier: Apache-2.0
#include "block_control.h"
#include "block_bitmap.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);

    constexpr auto ctrl_arg = TensorAccessorArgs<2>();
    const auto ctrl = TensorAccessor(ctrl_arg, get_common_arg_val<uint32_t>(0), 32);
    auto* meta = read_controls<U>(ctrl, get_write_ptr(9));
    const uint32_t owner = get_arg_val<uint32_t>(0);
    const uint32_t row = indexer::block_row(8 * owner + meta[3]);
    const uint32_t blocks = visible_blocks<U>(meta, row);
    const uint32_t count = blocks > 2048 ? (blocks + 2047) / 2048 : 0;
    const uint32_t remote = count;
    meta[0] = count;
    meta[1] = (blocks - 1) % 2048 + 1;
    meta[2] = blocks;
    meta[3] = row;
    constexpr uint32_t bytes = get_compile_time_arg_val(1);
    if (count) {
        meta[4] = get_write_ptr(15);
        meta[5] = bytes;
        meta[6] = get_read_ptr(17);
        for (uint32_t i = 7; i < 16 + planes; ++i) meta[i] = 0;
        // Zero the full output (also checked by the single-chip replay),
        // but only the visible prefix of intermediate bitmaps.
        clear_l1(meta[4], bytes);
        noc_async_write_barrier();
    }
    constexpr uint32_t ways = 2;
    constexpr uint32_t first = 0, step = 1;
    cb_push_back(9, 1);
    for (uint32_t i = first; i < remote; i += step) {
        // The full segmented row fits the picker's local memory. A
        // ready word per page allows any completion order, without a
        // remote write overwriting a run still being unpacked.
        cb_reserve_back(22, 2);
        auto* flag = reinterpret_cast<BlockMeta>(get_common_arg_val<uint32_t>(2) + 16 * i);
        noc_semaphore_wait(flag, 1);
        noc_semaphore_set(flag, 0);
        cb_push_back(22, 2);
    }
    noc_async_atomic_barrier();
    if (count)
        build_bitmap<1>(meta);
}
