// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/debug/assert.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/kernels/adaptive_chunk.hpp"

namespace ac4k::prefill {

// Both data movement processors use the same per-core geometry. Buffer IDs also
// drive the stock fused_swiglu compute kernel via its named compile-time args.
constexpr uint32_t TILE_HEIGHT = 32;
constexpr uint32_t X_RM_ELEM_BYTES = 2;
constexpr uint32_t GRID_X_NOC = 8;
constexpr uint32_t K_gate_tiles = 160;
constexpr uint32_t K_down_tiles = 9;
constexpr uint32_t N_down_tiles_full = K_gate_tiles;
constexpr uint32_t per_core_M_max = 4;
constexpr uint32_t per_core_N_gu = 2;
constexpr uint32_t per_core_N_d = N_down_tiles_full / GRID_X_NOC;
constexpr uint32_t in0_block_w_gu = 16;
constexpr uint32_t in0_block_w_d = per_core_N_gu;
constexpr uint32_t down_split_k = in0_block_w_d / 2;
constexpr uint32_t num_blocks_d = GRID_X_NOC;
constexpr uint32_t d_out_subblock_w = 5;
constexpr uint32_t experts_per_chip = 96;
constexpr uint32_t chunk_M_max = per_core_M_max * adaptive_chunk::kGridY;
constexpr uint32_t M_tiles_full = get_named_compile_time_arg_val("m_tiles_full");
constexpr uint32_t num_chunks_max = get_named_compile_time_arg_val("num_chunks_max");
constexpr bool writer_mcasts_in1 = get_named_compile_time_arg_val("writer_mcasts_in1") != 0;
constexpr uint32_t g_in1_block_num_tiles = per_core_N_gu * in0_block_w_gu;
constexpr uint32_t g_in0_block_tiles_max = per_core_M_max * in0_block_w_gu;
constexpr uint32_t act_tiles_max = per_core_M_max * in0_block_w_d;
constexpr uint32_t d_in0_block_num_tiles = per_core_M_max * in0_block_w_d;
constexpr uint32_t d_in1_block_num_tiles = per_core_N_d * in0_block_w_d;
constexpr uint32_t num_blocks_gu = K_gate_tiles / in0_block_w_gu;

constexpr uint32_t cb_in0_x = get_named_compile_time_arg_val("cb_in0_x");
constexpr uint32_t cb_in1_gate = get_named_compile_time_arg_val("cb_in1_gate");
constexpr uint32_t cb_in1_up = get_named_compile_time_arg_val("cb_in1_up");
constexpr uint32_t cb_in1_down = get_named_compile_time_arg_val("cb_in1_down");
constexpr uint32_t cb_in0_down_full = get_named_compile_time_arg_val("cb_in0_down_full");
constexpr uint32_t cb_counts_scratch = get_named_compile_time_arg_val("cb_counts_scratch");
constexpr uint32_t cb_idx_scratch = get_named_compile_time_arg_val("cb_idx_scratch");
constexpr uint32_t cb_start_scratch = get_named_compile_time_arg_val("cb_start_scratch");
constexpr uint32_t cb_x_rm = get_named_compile_time_arg_val("cb_x_rm");
constexpr uint32_t cb_activated = get_named_compile_time_arg_val("cb_activated");
constexpr uint32_t cb_x_tilized = get_named_compile_time_arg_val("cb_x_tilized");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");

// Matched to the 13 device semaphores in prefill_experts.py.
enum SemaphoreId : uint32_t {
    in1_ready_sem_id,
    in1_valid_sem_id,
    in0_ready_sem_id,
    in0_valid_sem_id,
    act_ready_sem_id,
    act_valid_sem_id,
    counts_valid_sem_id,
    mcast_go_sem_id,
    mcast_done_sem_id,
    down_go_sem_id,
    down_done_sem_id,
    up_go_sem_id,
    up_done_sem_id
};

// Equal DRAM bank pieces can split a block-column. Prefill uses a uniform two
// tiles per compute column, independent of bank ownership.
struct SplitKWeights288 {
    // Gate/Up pages are bank-interleaved along K. Each bank holds twenty K tiles
    // for each projection of each intermediate column. The prefill worker reads its own columns.
    template <class Acc>
    static FORCE_INLINE void read_gu(
        const Noc& noc,
        const Acc& acc,
        uint32_t up,
        uint32_t e,
        uint32_t column,
        uint32_t row,
        uint32_t ncols,
        uint32_t dst,
        uint32_t bytes) {
        const uint32_t bank = row / 20;
        for (uint32_t i = 0; i < ncols && 2 * column + i < 9; ++i) {
            const uint32_t page = ((((e * 9 + 2 * column + i) * 2 + up) * 20 + row % 20) * 8 + bank);
            noc.async_read(acc, CoreLocalMem<uint32_t>(dst + i * bytes), bytes, {.page_id = page}, {});
        }
    }

    // Down is N-sharded: bank b has the twenty output columns [20b, 20b+20).
    template <class Acc>
    static FORCE_INLINE void read_d(
        const Noc& noc, const Acc& acc, uint32_t e, uint32_t bank, uint32_t row, uint32_t dst, uint32_t bytes) {
#ifdef SPLITK_EP4_DOWN4
        // Adjacent columns of a four-tile group are contiguous in this bank.
        // The TensorAccessor resolves only the start page of each physical read.
        for (uint32_t group = 0; group < 5; ++group) {
            const uint32_t page = ((e * 5 + group) * 9 + row) * 4 * 8 + bank;
            noc.async_read(acc, CoreLocalMem<uint32_t>(dst + group * 4 * bytes), 4 * bytes, {.page_id = page}, {});
        }
#else
        for (uint32_t n = 0; n < 20; ++n) {
            const uint32_t page = ((e * 20 + n) * 9 + row) * 8 + bank;
            noc.async_read(acc, CoreLocalMem<uint32_t>(dst + n * bytes), bytes, {.page_id = page}, {});
        }
#endif
    }
};

template <uint32_t Experts>
struct RingWeights288 {
    static constexpr uint32_t kBanks = 8;
    static constexpr uint32_t kIntermediateTiles = 9;
    static constexpr uint32_t kBankPagesPerExpert = 14 * 7 * 4;
    static constexpr uint32_t kFullColumnPages = 23 * 7 * 4;  // ceil(160 / 7)
    static constexpr uint32_t kHalfColumnPages = 12 * 7 * 4;  // ceil(160 / 14)
    static constexpr uint32_t kDownGroups = 5;                // 20 output tiles per bank
    static constexpr uint32_t kDownRows = 14;                 // 9 input tiles padded to a multiple of 7

    static constexpr uint32_t gate_up_stream_page(uint32_t column, uint32_t row, uint32_t is_up) {
        if (column < 2) {
            return row * 4 + 2 * column + is_up;
        }
        return kFullColumnPages + (column - 2) * kHalfColumnPages + (row / 2) * 4 + 2 * (row % 2) + is_up;
    }

    static constexpr uint32_t down_row(uint32_t bank, uint32_t row) {
        const uint32_t chunk = row == 0 ? 0 : row - 1;
        const uint32_t offset = row == 1 ? 1 : 0;
        // W2's chunk order starts with this bank's own chunk and counts backward.
        // When the walk wraps, the two-row chunk 0 contributes an extra row.
        const uint32_t before = (bank + kBanks - chunk) % kBanks + (chunk > bank ? 1 : 0);
        return before + offset;
    }

    template <class Acc>
    static FORCE_INLINE void read_gu(
        const Noc& noc,
        const Acc& acc,
        uint32_t is_up,
        uint32_t expert,
        uint32_t column,
        uint32_t row,
        uint32_t ncols,
        uint32_t l1_base,
        uint32_t page_bytes) {
#pragma GCC unroll 2
        for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t tile = 2 * column + j;
            if (j < ncols && tile < kIntermediateTiles) {
                const uint32_t stream_page = gate_up_stream_page(tile, row, is_up);
                const uint32_t bank = stream_page / kBankPagesPerExpert;
                const uint32_t page =
                    (bank * Experts + expert) * kBankPagesPerExpert + stream_page % kBankPagesPerExpert;
                noc.async_read(
                    acc, CoreLocalMem<uint32_t>(l1_base + j * page_bytes), page_bytes, {.page_id = page}, {});
            }
        }
    }

    template <class Acc>
    static FORCE_INLINE void read_d(
        const Noc& noc,
        const Acc& acc,
        uint32_t expert,
        uint32_t bank,
        uint32_t row,
        uint32_t l1_base,
        uint32_t page_bytes) {
        const uint32_t base = (bank * Experts + expert) * kDownGroups;
        const uint32_t packed_row = down_row(bank, row);
        for (uint32_t group = 0; group < kDownGroups; ++group) {
            noc.async_read(
                acc,
                CoreLocalMem<uint32_t>(l1_base + 4 * group * page_bytes),
                4 * page_bytes,
                {.page_id = ((base + group) * kDownRows + packed_row) * 4},
                {});
        }
    }
};

#ifdef SPLITK_EP4_WEIGHTS
using Weights = SplitKWeights288;
#else
using Weights = RingWeights288<experts_per_chip>;
#endif

}  // namespace ac4k::prefill
