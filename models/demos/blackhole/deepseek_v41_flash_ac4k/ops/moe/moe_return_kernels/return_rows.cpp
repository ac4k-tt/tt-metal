// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "route_plan.h"
#ifdef RETURN_EXPERT_PROGRESS
#include "expert_progress.h"
#endif
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#ifdef FABRIC_2D
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#endif

namespace {
constexpr uint32_t row_bytes = 5120 * 2;
constexpr uint32_t packet_bytes = RETURN_PACKET_BYTES;
#ifndef SOURCE_SLOT_SHARDS
#define SOURCE_SLOT_SHARDS 8
#endif
#ifndef SOURCE_SLOT_ROWS
#define SOURCE_SLOT_ROWS 9
#endif

inline void wait_word(volatile tt_l1_ptr uint32_t* p, uint32_t wanted) {
    do {
        invalidate_l1_cache();
    } while (*p != wanted);
}

inline uint64_t dram_row(uint32_t base, uint32_t page) {
    return get_noc_addr_from_bank_id<true>(page % 8, base + (page / 8) * row_bytes);
}
#ifdef RETURN_NOTIFY_WORKERS
inline void notify_consumers() {
    const uint32_t ready = get_common_arg_val<uint32_t>(SOURCE_SLOT_SHARDS);
    for (uint32_t i = 0; i < RETURN_NOTIFY_WORKERS; ++i) {
        const uint32_t xy = get_common_arg_val<uint32_t>(SOURCE_SLOT_SHARDS + 1 + i);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, ready), 1);
    }
    noc_async_atomic_barrier();
}
#endif
}  // namespace

#include "../moe_verify_rows.h"

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
#endif

    constexpr uint32_t rows = get_compile_time_arg_val(0), tokens = get_compile_time_arg_val(1);
    constexpr uint32_t words = get_compile_time_arg_val(2), peer = get_compile_time_arg_val(3);
    constexpr bool remote = get_compile_time_arg_val(4);
    const uint32_t in = get_arg_val<uint32_t>(0), out = get_arg_val<uint32_t>(1);
    const auto inputs = TensorAccessor(TensorAccessorArgs<9>(), in, row_bytes);
    const uint32_t plan_addr = get_write_ptr(0), scratch = plan_addr + 4 * words;
    const auto plan_noc = get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(2));
#ifdef RETURN_EXPERT_PROGRESS
    constexpr uint32_t progress_args = SOURCE_SLOT_SHARDS + 1 + RETURN_NOTIFY_WORKERS;  // slot XYs, receiver credit and tail XYs
    auto* cursor = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(progress_args + 1));
    auto* planned = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(progress_args));
    const auto* prior_epoch = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));
    wait_word(planned, *prior_epoch + 1);
#endif
    noc_async_read(plan_noc, plan_addr, words * 4);
    noc_async_read_barrier();
    auto* plan = reinterpret_cast<volatile tt_l1_ptr splitk::RoutePlan*>(plan_addr);
    auto* hits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_addr + sizeof(splitk::RoutePlan));
    const uint32_t rx = get_arg_val<uint32_t>(5), ry = get_arg_val<uint32_t>(6);
    const uint32_t epoch_addr = get_arg_val<uint32_t>(7), ready_addr = get_arg_val<uint32_t>(8);
    const uint32_t done_addr = get_arg_val<uint32_t>(9), count_addr = get_arg_val<uint32_t>(10);
    auto word = [](uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); };
    const uint32_t epoch = *word(epoch_addr) + 1;
    *word(epoch_addr) = epoch;
    uint32_t sent = 0;
    tt::tt_fabric::RoutingPlaneConnectionManager mgr;
    volatile PACKET_HEADER_TYPE* header = nullptr;
    if constexpr (remote) {
#ifdef FABRIC_2D
        constexpr bool serialized = get_compile_time_arg_val(5);
        if constexpr (serialized) {
            constexpr uint32_t previous_count = get_compile_time_arg_val(6);
            constexpr uint32_t first_wave = get_compile_time_arg_val(7);
            const auto phase_credit = word(get_arg_val<uint32_t>(12));
            const uint32_t expected = (epoch - first_wave) * previous_count;
            do {
                invalidate_l1_cache();
            } while (static_cast<int32_t>(*phase_credit - expected) < 0);
        }
        *word(done_addr) = 0;
        *word(count_addr) = 0;
        size_t base = 13 + 2 * get_compile_time_arg_val(8);
        mgr = tt::tt_fabric::RoutingPlaneConnectionManager::build_from_args<
            tt::tt_fabric::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION>(base, 1);
        PacketHeaderPool::reset();
        header = PacketHeaderPool::allocate_header();
        auto& dest = mgr.get(0);
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_atomic_inc(
            &dest.sender, header, dest.dst_dev_id, dest.dst_mesh_id, {get_noc_addr(rx, ry, ready_addr), 1});
        noc_async_writes_flushed();
        wait_word(word(ready_addr), epoch);  // destination has reset its per-call data counter
#else
        static_assert(!remote, "Sparse return requires FABRIC_2D");
#endif
    }
#ifdef RETURN_EXPERT_PROGRESS
    // Empty plans preserve this cumulative base. Each generation adds at most 96 experts.
    const uint32_t base = cursor[16];
    cursor[16] = base + plan->active_count;
    uint32_t ordinal = 0, available = 0;
#else
    // A producer may reach the next invocation early. An increasing credit
    // count allows this worker to observe either the exact or a later total.
    const auto gate = word(get_arg_val<uint32_t>(11));
    do {
        invalidate_l1_cache();
    } while (static_cast<int32_t>(*gate - epoch * 8) < 0);
#endif
    constexpr uint32_t depth = RETURN_READ_AHEAD;
#ifdef SLOT_RECEIPTS
    static_assert(packet_bytes == row_bytes);
    const uint32_t receipts = get_common_arg_val<uint32_t>(SLOT_RECEIPTS);
    uint64_t receipt_addr[depth];
#endif
    uint64_t destination[depth];
    uint32_t lengths[depth];
    uint32_t issued = 0, retired = 0;
    auto transmit = [&](uint32_t sequence) {
        const uint32_t index = sequence % depth;
        const uint32_t payload = scratch + index * packet_bytes;
        const uint32_t n = lengths[index];
        if constexpr (depth == 1) {
            noc_async_read_barrier();
        } else {
            noc_async_read_barrier_with_trid(index + 1);
        }
        if constexpr (remote) {
#ifdef FABRIC_2D
            auto& dest = mgr.get(0);
#ifdef SLOT_RECEIPTS
            const auto ack_addr = receipt_addr[index];
#endif
            tt::tt_fabric::mesh::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &dest.sender, header, dest.dst_dev_id, dest.dst_mesh_id, payload, n,
#ifdef SLOT_RECEIPTS
                {destination[index], ack_addr, 1, true});
#else
                {destination[index], get_noc_addr(rx, ry, done_addr), 1, true});
#endif
            noc_async_writes_flushed();
            ++sent;
#endif
        } else {
            noc_async_write(payload, destination[index], n);
            noc_async_write_barrier();
#ifdef SLOT_RECEIPTS
            noc_semaphore_inc(receipt_addr[index], 1);
#endif
        }
    };
    if constexpr (depth > 1) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK);
    }
    for (uint32_t i = 0; i < plan->hit_count; ++i) {
        const uint32_t row = splitk::source_row(hits[i]), slot = splitk::source_slot(hits[i]);
        if (row / tokens != peer) { continue; }
#ifdef RETURN_EXPERT_PROGRESS
        // The native H8 plan orders both active IDs and hit spans by expert. Skip spans with no local peer hits.
        ordinal = moe_return::ordinal_for_hit(*plan, i, ordinal);
        if (available <= ordinal) {
            const uint32_t target = base + ordinal + 1;
            for (uint32_t writer = 0; writer < 16; ++writer) {
                invalidate_l1_cache();
                while (!moe_return::ready(cursor[writer], target)) {
                    // Previous experts' DMA requests already own these scratch pages. Forward one while
                    // the next expert is still writing, and poll again before retiring the next page.
                    if (retired != issued) transmit(retired++);
                    invalidate_l1_cache();
                }
            }
            available = ordinal + 1;
        }
#endif
        const uint64_t src = inputs.get_noc_addr(slot * rows + row);
        const uint32_t page = slot * tokens + row % tokens;
#ifdef SOURCE_SLOT_L1
        const uint32_t xy = get_common_arg_val<uint32_t>(page / SOURCE_SLOT_ROWS);
        const uint32_t local_address = out + (page % SOURCE_SLOT_ROWS) * row_bytes;
        const uint8_t target_noc = remote ? tt::tt_fabric::edm_to_local_chip_noc : noc_index;
        const uint64_t dst = get_noc_addr(xy & 0xff, xy >> 8, local_address, target_noc);
#else
        const uint64_t dst = dram_row(out, page);
#endif
        for (uint32_t off = 0; off < row_bytes; off += packet_bytes) {
            const uint32_t n = (row_bytes - off < packet_bytes) ? row_bytes - off : packet_bytes;
            if constexpr (depth > 1) {
                if (issued - retired == depth) {
                    transmit(retired++);
                }
            }
            const uint32_t index = issued % depth;
            const uint32_t payload = scratch + index * packet_bytes;
#ifdef SLOT_RECEIPTS
            const uint32_t sink = get_common_arg_val<uint32_t>(SLOT_RECEIPTS + 1 + slot);
            receipt_addr[index] = get_noc_addr(sink & 255, sink >> 8, receipts, target_noc);
#endif
            destination[index] = dst + off;
            lengths[index] = n;
            if constexpr (depth > 1) {
                noc_async_read_set_trid(index + 1);
            }
            noc_async_read(src + off, payload, n);
            if constexpr (depth > 1) {
                noc_async_read_set_trid(0);
            }
            ++issued;
            if constexpr (depth == 1) {
                transmit(retired++);
            }
        }
    }
    while (retired != issued) {
        transmit(retired++);
    }
#ifdef RETURN_EXPERT_PROGRESS
    // No further reads touch owner slots. Zero-hit peers also acknowledge consuming the current plan.
    const uint32_t ack = get_semaphore(15);
    for (uint32_t writer = 0; writer < 16; ++writer) {
        const uint32_t xy = get_common_arg_val<uint32_t>(progress_args + 2 + writer);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, ack), 1);
    }
    noc_async_atomic_barrier();
#endif
#ifdef SLOT_RECEIPTS
    // A window with no local source rows can still serve remote experts.
    // It receives no callbacks. Every other source waits for six complete
    // planes before allowing a future generation to write these endpoints.
    if constexpr (!remote) {
        if (moe_verify::window().count) {
            auto* all = word(receipts);
            noc_semaphore_wait(all, 6);
            noc_semaphore_set(all, 0);
        }
    }
#elif defined(RETURN_NOTIFY_WORKERS)
    if constexpr (!remote) {
        notify_consumers();
    }
#endif
    if constexpr (remote) {
#ifdef FABRIC_2D
        // Even a zero-hit sender publishes a count. Each counted write acknowledges
        // destination NoC completion, independently of arrival order.
        auto& dest = mgr.get(0);
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_inline_write(
            &dest.sender, header, dest.dst_dev_id, dest.dst_mesh_id,
            {get_noc_addr(rx, ry, count_addr), sent + 1});
        noc_async_writes_flushed();
        uint32_t expected;
        do {
            invalidate_l1_cache();
            expected = *word(count_addr);
        } while (!expected);
#ifdef SLOT_RECEIPTS
        if (moe_verify::window().count) {
            auto* all = word(receipts);
            noc_semaphore_wait(all, 6);
            noc_semaphore_set(all, 0);
        }
#else
        wait_word(word(done_addr), expected - 1);
        // The source can start folding after the last acknowledged data write.
#if defined(RETURN_NOTIFY_WORKERS) && !defined(RETURN_NOTIFY_AFTER_CLOSE)
        notify_consumers();
#endif
#endif
        mgr.close();
        noc_async_full_barrier();
#if defined(RETURN_NOTIFY_WORKERS) && defined(RETURN_NOTIFY_AFTER_CLOSE)
        notify_consumers();
#elif defined(ETP_RELEASE_ARG)
        // Reserve the VC0 handshake until *after* connection teardown. The ETP
        // senders may open then, but cannot send until their own stripe arrives.
#ifdef MOE_WINDOW_ARG
        if (moe_verify::window().count)
#endif
        {
            for (uint32_t i = 0; i < ETP_READERS; ++i) {
                const uint32_t xy = get_common_arg_val<uint32_t>(ETP_RELEASE_ARG + i);
                noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(14)), 1);
            }
            noc_async_atomic_barrier();
        }
#endif
        // A later wave may reuse our VC0 handshake record only after teardown.
        // The last wave releases the first wave of the next replay.
        if constexpr (get_compile_time_arg_val(5)) {
            constexpr uint32_t next_count = get_compile_time_arg_val(8);
            const uint32_t credit = get_arg_val<uint32_t>(12);
            for (uint32_t i = 0; i < next_count; ++i) {
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(13 + 2*i),
                                               get_arg_val<uint32_t>(14 + 2*i), credit), 1);
            }
            noc_async_atomic_barrier();
        }
#endif
    }
}
