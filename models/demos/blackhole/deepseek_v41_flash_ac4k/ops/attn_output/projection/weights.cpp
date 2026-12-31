// SPDX-License-Identifier: Apache-2.0
// One logical bank per projection reader. Change only the column owner,
// preserving ascending K and the exact original CB1 packet order.
#include "api/dataflow/dataflow_api.h"
#include "columns.hpp"

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t lane = get_arg_val<uint32_t>(1);
    constexpr uint32_t bytes = 1088;
    constexpr uint32_t packet = 32;
    constexpr uint32_t batches = get_compile_time_arg_val(0);
    static_assert(batches == 4 || batches == 18);
    const uint32_t wa = get_common_arg_val<uint32_t>(0) + 16 * 4 * bytes;
    const uint32_t wb = get_common_arg_val<uint32_t>(1);
    const uint64_t source = get_noc_addr_from_bank_id<true>(bank, 0);
    noc_async_read_one_packet_set_state<true>(source, bytes, 0);
    cb_reserve_back(1, batches * packet);
    const uint32_t ring = get_write_ptr(1);
    // Each reader delivers 2*128 and 10*32 tiles. K still advances by
    // four or twenty physical pages within the same bank.
    for (uint32_t batch = 0; batch < 18; ++batch) {
        const bool a = batch < 8;
        const uint32_t col =
            a ? wo_columns::wo_a(lane, batch / 4) : wo_columns::wo_b(bank, lane, (batch - 8) / 2, batch & 1);
        const uint32_t k = a ? packet * (batch % 4) : 0;
        const uint32_t stride = a ? 4 : 20;
        const uint32_t addr = static_cast<uint32_t>(source) + (a ? wa : wb) + (col + k * stride) * bytes;
        const uint32_t dst = ring + (batch % batches) * packet * bytes;
        // The full set is already reserved. Only a short ring needs
        // credits from compute to recycle slots. Keep two reads in flight.
        if constexpr (batches != 18) {
            cb_reserve_back(1, 2 * packet);
        }
        noc_async_read_set_trid(1 + (batch & 1));
#pragma GCC unroll 8
        for (uint32_t j = 0; j < packet; ++j) {
            noc_async_read_one_packet_with_state(addr + j * stride * bytes, dst + j * bytes);
        }
        if (batch) {
            noc_async_read_barrier_with_trid(2 - (batch & 1));
            cb_push_back(1, packet);
        }
    }
    noc_async_read_set_trid(0);
    if constexpr (batches == 18) {
        noc_async_read_barrier_with_trid(2);
    } else {
        noc_async_read_barrier();
    }
    cb_push_back(1, packet);
}
