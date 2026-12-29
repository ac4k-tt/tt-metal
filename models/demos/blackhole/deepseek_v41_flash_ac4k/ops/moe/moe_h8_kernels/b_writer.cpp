// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "splitk_link.h"
#include "splitk_bf16_rows.h"


#include "route_loop.h"
#ifdef H8_SHARE_ROWS
#include "share_rows.h"
#endif

static void run_block(const splitk::ExpertBlock& block) {
    using namespace splitk;
    const uint32_t output = get_arg_val<uint32_t>(3);
    const uint32_t bank = get_arg_val<uint32_t>(6);
    cb_reserve_back(cb_activation, columns);
    {
        const uint32_t ready = get_arg_val<uint32_t>(24) + (block.sequence * 10 + columns) * sizeof(uint32_t);
        auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
        for (uint32_t j = 0; j < columns; ++j) {
            const uint32_t prefix = (1u << (j + 1)) - 1;
            do { invalidate_l1_cache(); } while ((*mask & prefix) != prefix);
            cb_push_back(cb_activation, 1);
        }
        noc_semaphore_set(mask, 0);
    }
    const uint32_t row_count = get_arg_val<uint32_t>(4);
    cb_wait_front(cb_output, output_tiles);
    // For a contiguous short block, CB6 publication follows the final PACK
    // to slot L1. Both paths publish the completion epoch only after final writes.
    const bool upper = get_absolute_logical_y() == PAIRED_DOWN_READERS;
    constexpr uint32_t low_bytes = 320 * sizeof(uint16_t);
    const uint32_t offset = upper ? low_bytes : 0, bytes = upper ? 1280 - low_bytes : low_bytes;
#ifdef H8_DRAM_RETURN
    const auto rows = TensorAccessor(TensorAccessorArgs<16>(), output, 10240);
    for (uint32_t r = 0; r < block.rows; ++r) {
        auto write = [&](uint32_t hit) {
            const uint32_t page = source_slot(hit) * row_count + source_row(hit);
            const auto dst = rows.get_noc_addr(page, bank * 1280 + offset);
            noc_async_write(get_read_ptr(cb_output) + r * 1280 + offset, dst, bytes);
        };
#ifdef H8_SHARE_ROWS
        auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(get_arg_val<uint32_t>(24));
        const auto* scatter = slot_scatter(plan);
        if (scatter->enabled) {
            const auto* start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan + 1);
            const uint32_t group = block.hits + r - start;
            for (uint32_t i = scatter->offsets[group]; i < scatter->offsets[group+1]; ++i) write(scatter->hits[i]);
        } else {
            write(block.hits[r]);
        }
#else
        write(block.hits[r]);
#endif
    }
    // Local CB6 is reusable once its payload departs. The final DRAM ACK
    // barrier precedes every completion credit seen by Fabric return.
    noc_async_writes_flushed();
#else
    if (upper || !can_pack_down_to_slots(block, row_count)) {
        for (uint32_t r = 0; r < block.rows; ++r) {
            const uint32_t hit = block.hits[r];
            const uint32_t page = source_slot(hit) * row_count + source_row(hit);
            // B[bank] owns all 640 columns of this output shard in its local L1.
            const auto dst = get_noc_addr(bx(bank), by(bank), output + page * 1280);
            noc_async_write(get_read_ptr(cb_output) + r*1280 + offset, dst + offset, bytes);
        }
        noc_async_write_barrier();
    }
#endif
    cb_pop_front(cb_output, output_tiles);
    constexpr uint32_t chunk = COLD_RING / 2;
    if ((block.sequence + 1) % chunk == 0 && block.sequence / chunk * chunk + COLD_RING < STREAM_EXPERTS) {
        const uint32_t slot = block.sequence / chunk;
        const uint32_t addr = get_arg_val<uint32_t>(24) + (slot * 10 + columns) * 4;
        // All sixteen downstream workers completed matmul and have released the
        // previous nine activation-page sets. Each panel waits on its own copy.
        for (uint32_t j = 0; j < columns; ++j) {
            const uint32_t peer = 100 + 2 * j;
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(peer), get_arg_val<uint32_t>(peer + 1), addr), 1);
        }
    }

}



#include "../moe_verify_rows.h"

#ifdef H8_OWNER_COMMON
#include "fused_owner.h"
#endif

void kernel_main() {
#ifdef H8_OWNER_COMMON
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif
    splitk::prepare_owner();
#endif
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif

#ifdef H8_EXPERT_PROGRESS
    using namespace splitk;
    auto* completed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    const uint32_t planned = get_common_arg_val<uint32_t>(1);
    const uint32_t cursor = get_common_arg_val<uint32_t>(2);
    const uint32_t writer = get_arg_val<uint32_t>(6) + (get_absolute_logical_y() == PAIRED_DOWN_READERS ? 8 : 0);
    auto receiver = [](uint32_t peer, uint32_t address) {
        const uint32_t xy = get_common_arg_val<uint32_t>(3 + peer);
        return get_noc_addr(xy & 255, xy >> 8, address);
    };
    if (writer == 0) {
        // This same BRISC produced the full original return plan in owner_prepare.
        for (uint32_t peer = 0; peer < 4; ++peer) noc_semaphore_inc(receiver(peer, planned), 1);
        noc_async_atomic_barrier();
    }
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(get_arg_val<uint32_t>(24));
    const auto* hits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(plan + 1);
    uint32_t count = *completed;
    for_each_block([&](const ExpertBlock& block) {
        run_block(block);
        if (block.hits + block.rows == hits + plan->offsets[block.id + 1]) {
            noc_async_write_barrier();
            ++count;
            for (uint32_t peer = 0; peer < 4; ++peer) {
                noc_inline_dw_write(receiver(peer, cursor + writer * sizeof(uint32_t)), count);
            }
            noc_async_write_barrier();
        }
    });
    *completed = count;
    // No subsequent owner preparation or slot scatter on this writer can race the preceding reads.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(15)), 4);
#else
    splitk::for_each_block(run_block);
#ifdef H8_DRAM_RETURN
    noc_async_write_barrier();
    // Each source-return endpoint waits for all 16 writers, including an empty owner.
    constexpr uint32_t endpoints_arg = 118;
    const uint32_t done = get_semaphore(13);
    for (uint32_t endpoint = 0; endpoint < 4; ++endpoint) {
        const uint32_t arg = endpoints_arg + endpoint * 2;
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1), done), 1);
    }
#endif
#endif
    // The last block may return ring credits. The non-streaming path
    // can also signal return endpoints after its final DRAM write.
    noc_async_atomic_barrier();
}
