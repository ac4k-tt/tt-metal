// SPDX-License-Identifier: Apache-2.0
// Packetize the Draft gate's exact Top3. The two senders read their local
// copies of these records while staging X. The common owner plan has 96 IDs
// per group; only the first 32 are backed by weights in a Draft layer.
#include "api/dataflow/dataflow_api.h"
#include "../moe_verify_rows.h"

void kernel_main() {
    constexpr auto id_args = TensorAccessorArgs<0>();
    constexpr auto score_args = TensorAccessorArgs<id_args.next_compile_time_args_offset()>();
    constexpr uint32_t top_k = 3, bytes = top_k * sizeof(uint16_t);
#ifdef DRAFT_ROWS
    constexpr uint32_t rows = DRAFT_ROWS, live = rows;
#else
    constexpr uint32_t rows = 12;
    const auto& window = moe_verify::window();
    const uint32_t live = window.count;
#endif
    const auto ids = TensorAccessor(id_args, get_common_arg_val<uint32_t>(0), bytes);
    const auto scores = TensorAccessor(score_args, get_common_arg_val<uint32_t>(1), bytes);
    const uint32_t records = get_write_ptr(15);
    const uint32_t staging = records + rows * 32;
#ifdef DRAFT_ACTIVITY
    constexpr auto mask_args = TensorAccessorArgs<score_args.next_compile_time_args_offset()>();
    const auto active = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(2), 128);
    noc_async_read(active.get_noc_addr(0), records, 4);
#endif
    // Preserve the alignment of each small DRAM page.
    for (uint32_t r = 0; r < live; ++r) {
#ifdef DRAFT_ROWS
        const uint32_t page = r;
#else
        const uint32_t page = window.row[r];
#endif
        noc_async_read(ids.get_noc_addr(page), staging + r * 128, bytes);
        noc_async_read(scores.get_noc_addr(page), staging + r * 128 + 64, bytes);
    }
    noc_async_read_barrier();
#ifdef DRAFT_ACTIVITY
    const uint32_t users = live / 5;
    const uint32_t mask = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(records);
#endif
    for (uint32_t r = 0; r < live; ++r) {
        auto* rec = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(records + 32 * r);
#ifdef DRAFT_ACTIVITY
        // Draft rows are position-major. Publish invalid entries for all
        // five rows so that a reused slot never inherits an old route.
        if (!(mask & (1u << (r % users)))) {
            for (uint32_t j = 0; j < 8; ++j) {
                rec[j] = 0xffff;
                rec[8 + j] = 0;
            }
            continue;
        }
#endif
        const auto* in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(staging + 128 * r);
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t e = in[j];
            ASSERT(e < 128);
            rec[j] = e + 64 * (e / 32);
            rec[8 + j] = in[32 + j];
        }
        for (uint32_t j = top_k; j < 8; ++j) {
            rec[j] = 0xffff;
            rec[8 + j] = 0;
        }
    }
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), (1u << live) - 1);
}
