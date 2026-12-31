// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../moe_partial_kernels/dispatch_fields.h"

#ifndef SOURCE_SLOT_SHARDS
#define SOURCE_SLOT_SHARDS 8
#endif
#ifndef SOURCE_SLOT_ROWS
#define SOURCE_SLOT_ROWS 9
#endif

#include "../moe_verify_rows.h"

static inline void wait_for_returns() {
#ifdef WAIT_FOR_SOURCE_RETURN
    auto* epoch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(5 + SOURCE_SLOT_SHARDS + 1));
    const uint32_t generation = *epoch + 1;
    *epoch = generation;
    const auto* ready = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(5 + SOURCE_SLOT_SHARDS));
    const uint32_t target = generation * get_common_arg_val<uint32_t>(5 + SOURCE_SLOT_SHARDS + 2);
    do {
        invalidate_l1_cache();
    } while (static_cast<int32_t>(*ready - target) < 0);
#endif
}

void kernel_main() {
#ifdef DRAFT_ROWS
    constexpr uint32_t source_rows = DRAFT_ROWS, window_height = 32;
#else
    constexpr uint32_t source_rows = dsv41::moe::rows, window_height = get_tile_size(4) / 64;
    static_assert(window_height == 8 || window_height == 16);
#endif
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) return;
    const uint32_t live = moe_verify::window().count;
    // Even an idle source consumes its return epoch when a peer has work.
    if (!live) {
        wait_for_returns();
        return;
    }
#else
    constexpr uint32_t live = source_rows;
#endif

    using namespace dsv41::moe;
    // Even the wide Draft exchange publishes a single record buffer. Keep
    // the established loop shape for the compiler's NoC transfer schedule.
    constexpr uint32_t windows = 1;
    constexpr uint32_t face_rows = window_height == 8 ? 8 : 16;
    constexpr uint32_t tiles = get_compile_time_arg_val(0), height = window_height * windows, tile_bytes = height * 64;
    auto count = [&](uint32_t w) {
        return live;
    };
    constexpr uint32_t top_k = ROUTED_TOP_K;
    static_assert(top_k == 3);
    constexpr auto slot_args = TensorAccessorArgs<1>();
    constexpr auto shared_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
#ifndef SOURCE_SLOT_L1
    const auto slot_pages = TensorAccessor(slot_args, get_common_arg_val<uint32_t>(0), 10240);
#endif
    const auto shared = TensorAccessor(shared_args, get_common_arg_val<uint32_t>(1), 2048);
    const uint32_t records = get_common_arg_val<uint32_t>(2);
    const uint32_t x = get_common_arg_val<uint32_t>(3), y = get_common_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(0);
    cb_reserve_back(4, top_k * tiles);
    cb_reserve_back(1, top_k);
    cb_reserve_back(2, 1);
    cb_reserve_back(5, tiles);
    const uint32_t input = get_write_ptr(4), weights = get_write_ptr(1), scratch = get_write_ptr(2);
    const uint32_t fold = get_write_ptr(5);
    noc_async_read(get_noc_addr(x, y, records), scratch, source_rows * row_bytes);
    for (uint32_t j = 0; j < tiles; ++j) {
#ifdef MOE_WINDOW_ARG
        const auto src = shared.get_noc_addr(first + j);
        for (uint32_t w = 0; w < windows; ++w) {
            (&moe_verify::window())[w].transfer<face_rows * 32>(
                [&](uint32_t compact, uint32_t physical, uint32_t bytes) {
                    noc_async_read(src + physical, fold + j * tile_bytes + compact, bytes);
                });
        }
#else
        noc_async_read(shared.get_noc_addr(first + j), fold + j * tile_bytes, tile_bytes);
#endif
    }
    noc_async_read_barrier();
    cb_push_back(5, tiles);
    const auto* fields = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
    auto* score = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(weights);
    for (uint32_t k = 0; k < top_k; ++k) {
        for (uint32_t w = 0; w < windows; ++w) {
            for (uint32_t r = 0; r < window_height; ++r) {
                const uint16_t value = r < count(w) ? fields[field_offset(w * source_rows + r, true) / 2 + k] : 0;
                // Column broadcast reads one element on each of the two faces.
                const uint32_t at = (k * windows + w) * window_height * 32 + (r / 16) * 512 + (r % 16) * 16;
                score[at] = value;
                score[at + face_rows * 16] = value;
            }
        }
    }
    cb_push_back(1, top_k);
    wait_for_returns();
    constexpr uint32_t segment = tiles * 64;
#ifdef STREAM_SOURCE_SLOTS
    // Complete one slot for tilize while the next slot is already in flight.
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
#endif
    for (uint32_t k = 0; k < top_k; ++k) {
#ifdef STREAM_SOURCE_SLOTS
        noc_async_read_set_trid(1 + k % 2);
#endif
        const uint32_t block = input + k * height * segment;
        for (uint32_t w = 0; w < windows; ++w) {
            const uint32_t target = block + window_height * w * segment;
            for (uint32_t r = 0; r < count(w); ++r) {
                const uint32_t page = (k * windows + w) * source_rows + r;
                if constexpr (top_k == 3) {
                    if (fields[field_offset(w * source_rows + r, false) / 2 + k] == 0xffff) {
                        // A zero weight cannot suppress a stale NaN. Replace
                        // the entire input segment without touching that slot.
                        for (uint32_t off = 0; off < segment; off += MEM_ZEROS_SIZE) {
                            const uint32_t n = segment - off < MEM_ZEROS_SIZE ? segment - off : MEM_ZEROS_SIZE;
                            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), target + r * segment + off, n);
                        }
                        continue;
                    }
                }
#ifdef SOURCE_SLOT_L1
                const uint32_t xy = get_common_arg_val<uint32_t>(5 + page / SOURCE_SLOT_ROWS);
                const uint32_t local_address = get_common_arg_val<uint32_t>(0) + (page % SOURCE_SLOT_ROWS) * 10240;
                const uint64_t addr = get_noc_addr(xy & 0xff, xy >> 8, local_address);
#else
                const uint64_t addr = slot_pages.get_noc_addr(page);
#endif
                noc_async_read(addr + first * 64, target + r * segment, segment);
            }
#ifdef STREAM_SOURCE_SLOTS
            const uint32_t pad_bytes = (window_height - count(w)) * segment;
            for (uint32_t off = 0; off < pad_bytes; off += MEM_ZEROS_SIZE) {
                const uint32_t n = (pad_bytes - off < MEM_ZEROS_SIZE) ? pad_bytes - off : MEM_ZEROS_SIZE;
                noc_async_read(zero, target + count(w) * segment + off, n);
            }
#else
            auto* padding = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(target + count(w) * segment);
            for (uint32_t j = 0; j < (window_height - count(w)) * segment / 4; ++j) {
                padding[j] = 0;
            }
#endif
        }
#ifdef STREAM_SOURCE_SLOTS
        noc_async_read_set_trid(0);
        if (k > 0) {
            noc_async_read_barrier_with_trid(1 + (k - 1) % 2);
            cb_push_back(4, tiles);
        }
#endif
    }
#ifdef STREAM_SOURCE_SLOTS
    noc_async_read_barrier_with_trid(1 + (top_k - 1) % 2);
    cb_push_back(4, tiles);
#else
    noc_async_read_barrier();
    cb_push_back(4, top_k * tiles);
#endif
}
