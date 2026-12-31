// SPDX-License-Identifier: Apache-2.0
#include "block_control.h"
#include "block_jobs.h"

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0), owners = (6 * users + 7) / 8;
    constexpr auto ctrl_arg = TensorAccessorArgs<2>();
    const auto ctrl = TensorAccessor(ctrl_arg, get_common_arg_val<uint32_t>(0), 32);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    auto* meta = read_controls<users>(ctrl, get_write_ptr(9));
    using Jobs = indexer::BlockJobs<owners>;
    const auto jobs = Jobs::on_rank(meta[3], [&](uint32_t row) { return visible_blocks<users>(meta, row); });
    // Each page has a distinct inbox slot, including pinned-only tails.
    uint32_t assigned[Jobs::slots];
    const uint32_t count = jobs.assign(worker, assigned);
    uint32_t pending = Jobs::pending_mask(count);
    meta[0] = count;
    cb_push_back(9, 1);
    const uint32_t arrivals = get_common_arg_val<uint32_t>(1);
    const uint32_t inbox = get_write_ptr(20);
    for (uint32_t i = 0; i < count; ++i) {
        cb_reserve_back(20, 16);
        uint32_t slot;
        for (;;) {
            invalidate_l1_cache();
            for (slot = 0; slot < count; ++slot) {
                if (!(pending & (1u << slot)))
                    continue;
                // The newest-only page has no inbound packets.
                if (assigned[slot] >> 8 == 1 || *reinterpret_cast<BlockMeta>(arrivals + slot * 16) == 8)
                    break;
            }
            if (slot < count)
                break;
        }
        pending &= ~(1u << slot);
        const uint32_t work = assigned[slot];
        const uint32_t page = work & 63, owner = (work >> 6) & 3, active = work >> 8;
        // The CB20 count publishes this descriptor. Its physical address
        // remains the ticket chosen independently by all eight senders.
        meta[i + 1] = work | (slot << 20);
        const uint32_t base = inbox + slot * (8 * kChunkBytes);
        // A pinned-only page is a local job without any fabric payload.
        if (active > 1) {
            auto* flag = reinterpret_cast<BlockMeta>(arrivals + slot * 16);
            noc_semaphore_wait(flag, 8);
            noc_semaphore_set(flag, 0);
        }
        if (page * kBlockItems + active == jobs.blocks[owner]) {
            // No remote payload defines this column. Initialize every
            // input, including a stale or non-finite previous occupant.
            for (uint32_t rank = 0; rank < 8; ++rank)
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + rank * kChunkBytes)[active - 1] = 0x7f80;
        }
        cb_push_back(20, 16);
    }
}
