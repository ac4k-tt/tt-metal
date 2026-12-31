// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Adapted from the unified_routed_expert_ffn dataflow for AC4K's shared
// EP4 weights. One packed Gate/Up tensor and one Down tensor hold all experts.
#include "ep4_weights.hpp"
#include "expert_groups.hpp"

using namespace ac4k::prefill;

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t idx_table_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t my_mt = get_arg_val<uint32_t>(0);

    const uint32_t my_nt_gu = get_arg_val<uint32_t>(1);
    const uint32_t my_nt_d = my_nt_gu;
    const bool is_in1_sender = get_arg_val<uint32_t>(2) != 0;
    constexpr uint32_t in1_num_receivers = adaptive_chunk::kGridY - 1;
    const uint32_t in1_mcast_nx_start = get_arg_val<uint32_t>(3);
    const uint32_t in1_mcast_ny_start = get_arg_val<uint32_t>(4);
    const uint32_t in1_mcast_nx_end = get_arg_val<uint32_t>(5);
    const uint32_t in1_mcast_ny_end = get_arg_val<uint32_t>(6);
    const uint32_t in1_sender_nx = get_arg_val<uint32_t>(7);
    const uint32_t in1_sender_ny = get_arg_val<uint32_t>(8);
    constexpr uint32_t COUNTS_BCAST_RT = 9;
    constexpr uint32_t M_ROW_NOC_RT_OFFSET = COUNTS_BCAST_RT + 4;
    const uint32_t in0_mcast_nx_start = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET);
    const uint32_t in0_mcast_ny_start = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 1);
    const uint32_t in0_mcast_nx_end = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * (GRID_X_NOC - 1));
    const uint32_t in0_mcast_ny_end = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * (GRID_X_NOC - 1) + 1);
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr uint32_t x_rm_stick_bytes = K_gate_tiles * TILE_HEIGHT * X_RM_ELEM_BYTES;
    const auto x_acc_rm = TensorAccessor(x_args, x_addr, x_rm_stick_bytes);
    constexpr uint32_t gate_accessor_offset = x_args.next_compile_time_args_offset();
    constexpr auto gate_args = TensorAccessorArgs<gate_accessor_offset>();

    constexpr auto down_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr uint32_t counts_accessor_offset = down_args.next_compile_time_args_offset();
    constexpr auto counts_args = TensorAccessorArgs<counts_accessor_offset>();
    const auto counts_acc = TensorAccessor(counts_args, counts_addr);
    constexpr uint32_t idx_accessor_offset = counts_args.next_compile_time_args_offset();
    constexpr auto idx_args = TensorAccessorArgs<idx_accessor_offset>();
    const auto idx_acc = TensorAccessor(idx_args, idx_table_addr);
    const uint32_t start_addr = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t start_accessor_offset = idx_args.next_compile_time_args_offset();
    constexpr auto start_args = TensorAccessorArgs<start_accessor_offset>();
    const auto start_acc = TensorAccessor(start_args, start_addr);
    Noc noc;
    Noc noc_read(0);
    CircularBuffer cb_in1_gate_obj(cb_in1_gate);
    CircularBuffer cb_in1_up_obj(cb_in1_up);
    CircularBuffer cb_in1_down_obj(cb_in1_down);
    CircularBuffer cb_in0_down_full_obj(cb_in0_down_full);
    CircularBuffer cb_counts_scratch_obj(cb_counts_scratch);
    CircularBuffer cb_idx_scratch_obj(cb_idx_scratch);
    CircularBuffer cb_start_scratch_obj(cb_start_scratch);
    CircularBuffer cb_x_rm_obj(cb_x_rm);
    CircularBuffer cb_activated_obj(cb_activated);
    CircularBuffer cb_x_tilized_obj(cb_x_tilized);

    CircularBuffer x_stage_obj(cb_in0_x);
    Semaphore<> in1_ready_sem(in1_ready_sem_id);
    Semaphore<> in1_valid_sem(in1_valid_sem_id);
    Semaphore<> in0_ready_sem(in0_ready_sem_id);
    Semaphore<> in0_valid_sem(in0_valid_sem_id);
    Semaphore<> act_ready_sem(act_ready_sem_id);
    Semaphore<> act_valid_sem(act_valid_sem_id);
    Semaphore<> up_go_sem(up_go_sem_id);
    Semaphore<> up_done_sem(up_done_sem_id);

    Semaphore<> down_go_sem(down_go_sem_id);
    Semaphore<> down_done_sem(down_done_sem_id);
    Semaphore<> mcast_go_sem(mcast_go_sem_id);
    Semaphore<> mcast_done_sem(mcast_done_sem_id);

    // Read routing metadata once, then broadcast it to all workers.
    cb_counts_scratch_obj.reserve_back(1);
    cb_idx_scratch_obj.reserve_back(1);
    const uint32_t counts_l1 = cb_counts_scratch_obj.get_write_ptr();
    const uint32_t idx_l1 = cb_idx_scratch_obj.get_write_ptr();
    const uint32_t counts_page_size = counts_acc.get_aligned_page_size();
    const uint32_t idx_page_size = idx_acc.get_aligned_page_size();
    cb_start_scratch_obj.reserve_back(1);
    const uint32_t start_l1 = cb_start_scratch_obj.get_write_ptr();
    const uint32_t start_page_size = start_acc.get_aligned_page_size();
    {
        const bool is_counts_reader = my_mt == 0 && my_nt_gu == 0;
        const uint32_t cb_nx_start = get_arg_val<uint32_t>(COUNTS_BCAST_RT);
        const uint32_t cb_ny_start = get_arg_val<uint32_t>(COUNTS_BCAST_RT + 1);
        const uint32_t cb_nx_end = get_arg_val<uint32_t>(COUNTS_BCAST_RT + 2);
        const uint32_t cb_ny_end = get_arg_val<uint32_t>(COUNTS_BCAST_RT + 3);
        Semaphore<> counts_valid_sem(counts_valid_sem_id);
        constexpr uint32_t counts_num_receivers = GRID_X_NOC * adaptive_chunk::kGridY - 1;
        if (is_counts_reader) {
            noc_read.async_read(counts_acc, CoreLocalMem<uint32_t>(counts_l1), counts_page_size, {.page_id = 0}, {});
            noc_read.async_read(idx_acc, CoreLocalMem<uint32_t>(idx_l1), idx_page_size, {.page_id = 0}, {});
            noc_read.async_read(start_acc, CoreLocalMem<uint32_t>(start_l1), start_page_size, {.page_id = 0}, {});
            noc_read.async_read_barrier();
#ifdef EP4_EXPERT_GROUPS
            static_assert(EP4_EXPERT_GROUPS * adaptive_chunk::kGridY == 8);
            select_experts<EP4_EXPERT_GROUPS, experts_per_chip>(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_l1),
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(idx_l1),
                get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * GRID_X_NOC));
#endif
            if (counts_num_receivers > 0) {
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(counts_l1),
                    cb_counts_scratch_obj,
                    counts_page_size,
                    counts_num_receivers,
                    {.offset_bytes = 0},
                    {.noc_x_start = cb_nx_start,
                     .noc_y_start = cb_ny_start,
                     .noc_x_end = cb_nx_end,
                     .noc_y_end = cb_ny_end},
                    /*linked=*/true);
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(idx_l1),
                    cb_idx_scratch_obj,
                    idx_page_size,
                    counts_num_receivers,
                    {.offset_bytes = 0},
                    {.noc_x_start = cb_nx_start,
                     .noc_y_start = cb_ny_start,
                     .noc_x_end = cb_nx_end,
                     .noc_y_end = cb_ny_end},
                    /*linked=*/true);
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(start_l1),
                    cb_start_scratch_obj,
                    start_page_size,
                    counts_num_receivers,
                    {.offset_bytes = 0},
                    {.noc_x_start = cb_nx_start,
                     .noc_y_start = cb_ny_start,
                     .noc_x_end = cb_nx_end,
                     .noc_y_end = cb_ny_end},
                    /*linked=*/true);
                noc.async_writes_flushed();
                counts_valid_sem.set(1);
                counts_valid_sem.set_multicast<NocOptions::DEFAULT>(
                    noc, cb_nx_start, cb_ny_start, cb_nx_end, cb_ny_end, counts_num_receivers);
            }
        } else {
            counts_valid_sem.wait(1);
            counts_valid_sem.set(0);
        }
    }
    cb_counts_scratch_obj.push_back(1);
    cb_idx_scratch_obj.push_back(1);
    const volatile tt_l1_ptr uint32_t* counts_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_l1);
    const volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
    cb_start_scratch_obj.push_back(1);
    const volatile tt_l1_ptr uint32_t* start_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(start_l1);
    const uint32_t x_tile_bytes = get_tile_size(cb_in0_x);
    const uint32_t gate_tile_bytes = get_tile_size(cb_in1_gate);
    const uint32_t up_tile_bytes = get_tile_size(cb_in1_up);
    const uint32_t down_tile_bytes = get_tile_size(cb_in1_down);
    constexpr uint32_t IN1_VALID = 1;
    constexpr uint32_t IN0_VALID = 1;
    uint32_t up_seq = 0;
    uint32_t down_seq = 0;
    uint32_t mc_seq = 0;

    const auto gate_acc = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(4), gate_tile_bytes);
    const auto down_acc = TensorAccessor(down_args, get_common_arg_val<uint32_t>(5), down_tile_bytes);

    for (uint32_t local_expert_id = 0; local_expert_id < experts_per_chip; ++local_expert_id) {
        const uint32_t global_expert_id = idx_ptr[local_expert_id];

        const uint32_t count_value = counts_ptr[global_expert_id];
        const uint32_t count_tiles_raw = (count_value + TILE_HEIGHT - 1) / TILE_HEIGHT;
        const uint32_t count_tiles =
            adaptive_chunk::clamp_count_tiles(count_tiles_raw, chunk_M_max, num_chunks_max, M_tiles_full);
        ASSERT(count_tiles == count_tiles_raw);
        const uint32_t effective_chunks = adaptive_chunk::num_chunks(count_tiles, chunk_M_max);
        const uint32_t x_start_stick = start_ptr[global_expert_id];
        for (uint32_t chunk = 0; chunk < effective_chunks; ++chunk) {
            const uint32_t per_core_M = adaptive_chunk::per_core_M_for_chunk(chunk, count_tiles, chunk_M_max);
            const uint32_t this_core_first_row = chunk * chunk_M_max + my_mt * per_core_M;
            const uint32_t valid_tile_rows =
                (this_core_first_row < count_tiles)
                    ? ((count_tiles - this_core_first_row < per_core_M) ? (count_tiles - this_core_first_row)
                                                                        : per_core_M)
                    : 0;

            // Issue row-major input reads ahead of tilization and multicast. For each
            // block the owner rotates among columns that aren't weight senders.
            auto issue_x_rm_block = [&](uint32_t b) {
                constexpr uint32_t rm_kblock_bytes = in0_block_w_gu * TILE_HEIGHT * X_RM_ELEM_BYTES;
                const uint32_t col_off_bytes = b * rm_kblock_bytes;
                cb_x_rm_obj.reserve_back(g_in0_block_tiles_max);
                uint32_t l1_x = cb_x_rm_obj.get_write_ptr();
                for (uint32_t m = 0; m < valid_tile_rows; ++m) {
                    const uint32_t row_base = (this_core_first_row + m) * TILE_HEIGHT;
                    const uint32_t real_r =
                        (row_base + TILE_HEIGHT <= count_value) ? TILE_HEIGHT : (count_value - row_base);
                    for (uint32_t r = 0; r < real_r; ++r) {
                        const uint32_t stick = x_start_stick + row_base + r;
                        noc_read.async_read(
                            x_acc_rm,
                            CoreLocalMem<uint32_t>(l1_x),
                            rm_kblock_bytes,
                            {.page_id = stick, .offset_bytes = col_off_bytes},
                            {});
                        l1_x += rm_kblock_bytes;
                    }
                    l1_x += (TILE_HEIGHT - real_r) * rm_kblock_bytes;
                }
            };
            auto finish_x_rm_block = [&]() {
                noc_read.async_read_barrier();
                cb_x_rm_obj.push_back(g_in0_block_tiles_max);
            };
            const uint32_t x_period = adaptive_chunk::x_owner_period(GRID_X_NOC, my_mt);
            const auto x_owner_of = [&](uint32_t b) {
                return adaptive_chunk::x_owner_col(b, GRID_X_NOC, my_mt, x_period);
            };
            const auto owns_x = [&](uint32_t b) { return b < num_blocks_gu && x_owner_of(b) == my_nt_gu; };
            constexpr uint32_t kAhead = adaptive_chunk::kXTilizeLookahead;
            for (uint32_t b = 0; b < kAhead + 2; ++b) {
                if (owns_x(b)) {
                    issue_x_rm_block(b);
                    if (b < kAhead) {
                        finish_x_rm_block();
                    }
                }
            }
            for (uint32_t kb = 0; kb < num_blocks_gu; ++kb) {
                const uint32_t x_owner_gx = x_owner_of(kb);
                const bool is_x_owner = my_nt_gu == x_owner_gx;
                if (owns_x(kb + kAhead)) {
                    finish_x_rm_block();
                }
                x_stage_obj.reserve_back(g_in0_block_tiles_max);
                cb_in1_gate_obj.reserve_back(g_in1_block_num_tiles);
                cb_in1_up_obj.reserve_back(g_in1_block_num_tiles);
                if (is_in1_sender) {
                    ++up_seq;
                    up_go_sem.set(up_seq);
                }
                if (!is_x_owner) {
                    in0_valid_sem.set(0);
                    const uint32_t owner_nx = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * x_owner_gx + 0);
                    const uint32_t owner_ny = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * x_owner_gx + 1);
                    in0_ready_sem.up(noc, owner_nx, owner_ny, 1);
                }
                if (!is_in1_sender) {
                    in1_valid_sem.set(0);
                    in1_ready_sem.up(noc, in1_sender_nx, in1_sender_ny, 1);
                }
                if (is_x_owner) {
                    cb_x_tilized_obj.wait_front(g_in0_block_tiles_max);
                    in0_ready_sem.wait(GRID_X_NOC - 1);
                    in0_ready_sem.set(0);
                    const uint32_t src_l1 = cb_x_tilized_obj.get_read_ptr();
                    const uint32_t mcast_bytes = valid_tile_rows * in0_block_w_gu * x_tile_bytes;
                    if (mcast_bytes > 0) {
                        noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                            CoreLocalMem<uint32_t>(src_l1),
                            x_stage_obj,
                            mcast_bytes,
                            GRID_X_NOC,
                            {.offset_bytes = 0},
                            {.noc_x_start = in0_mcast_nx_start,
                             .noc_y_start = in0_mcast_ny_start,
                             .noc_x_end = in0_mcast_nx_end,
                             .noc_y_end = in0_mcast_ny_end},
                            /*linked=*/true);
                    }
                    noc.async_writes_flushed();
                    in0_valid_sem.set(IN0_VALID);
                    in0_valid_sem.set_multicast<NocOptions::MCAST_INCL_SRC>(
                        noc, in0_mcast_nx_start, in0_mcast_ny_start, in0_mcast_nx_end, in0_mcast_ny_end, GRID_X_NOC);
                    noc.async_write_barrier();
                    cb_x_tilized_obj.pop_front(g_in0_block_tiles_max);
                    x_stage_obj.push_back(g_in0_block_tiles_max);
                }

                // NoC 0 reads Gate while NoC 1 reads Up. The sender must finish
                // multicasting a double-buffered slot before it can be overwritten.
                if (is_in1_sender) {
                    if constexpr (writer_mcasts_in1) {
                        ++mc_seq;
                        if (mc_seq >= 3) {
                            mcast_done_sem.wait_min(mc_seq - 2);
                        }
                    } else {
                        in1_ready_sem.wait(in1_num_receivers);
                        in1_ready_sem.set(0);
                    }
                    uint32_t l1_w_gate = cb_in1_gate_obj.get_write_ptr();
                    const uint32_t gate_block_start = l1_w_gate;
                    for (uint32_t k = 0; k < in0_block_w_gu; ++k) {
                        Weights::read_gu(
                            noc_read,
                            gate_acc,
                            0,
                            local_expert_id,
                            my_nt_gu,
                            kb * in0_block_w_gu + k,
                            per_core_N_gu,
                            l1_w_gate,
                            gate_tile_bytes);
                        l1_w_gate += per_core_N_gu * gate_tile_bytes;
                    }

                    const uint32_t up_block_start = cb_in1_up_obj.get_write_ptr();
                    noc_read.async_read_barrier();
                    if constexpr (writer_mcasts_in1) {
                        mcast_go_sem.set(mc_seq);
                    }
                    up_done_sem.wait_min(up_seq);
                    if (!writer_mcasts_in1 && in1_num_receivers > 0) {
                        const uint32_t gate_block_bytes = g_in1_block_num_tiles * gate_tile_bytes;
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(gate_block_start),
                            cb_in1_gate_obj,
                            gate_block_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mcast_nx_start,
                             .noc_y_start = in1_mcast_ny_start,
                             .noc_x_end = in1_mcast_nx_end,
                             .noc_y_end = in1_mcast_ny_end},
                            /*linked=*/true);
                        const uint32_t up_block_bytes = g_in1_block_num_tiles * up_tile_bytes;
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(up_block_start),
                            cb_in1_up_obj,
                            up_block_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mcast_nx_start,
                             .noc_y_start = in1_mcast_ny_start,
                             .noc_x_end = in1_mcast_nx_end,
                             .noc_y_end = in1_mcast_ny_end},
                            /*linked=*/true);
                    }
                    cb_in1_gate_obj.push_back(g_in1_block_num_tiles);
                    cb_in1_up_obj.push_back(g_in1_block_num_tiles);
                    if (!writer_mcasts_in1 && in1_num_receivers > 0) {
                        noc.async_writes_flushed();
                        in1_valid_sem.set(IN1_VALID);
                        in1_valid_sem.set_multicast<NocOptions::DEFAULT>(
                            noc,
                            in1_mcast_nx_start,
                            in1_mcast_ny_start,
                            in1_mcast_nx_end,
                            in1_mcast_ny_end,
                            in1_num_receivers);
                    }
                }
                if (!is_x_owner) {
                    in0_valid_sem.wait(IN0_VALID);
                    x_stage_obj.push_back(g_in0_block_tiles_max);
                }
                if (!is_in1_sender) {
                    in1_valid_sem.wait(IN1_VALID);
                    cb_in1_gate_obj.push_back(g_in1_block_num_tiles);
                    cb_in1_up_obj.push_back(g_in1_block_num_tiles);
                }
                if (owns_x(kb + kAhead + 2)) {
                    issue_x_rm_block(kb + kAhead + 2);
                }
            }
            if constexpr (writer_mcasts_in1) {
                if (is_in1_sender) {
                    mcast_done_sem.wait_min(mc_seq);
                }
            }

            // For Down each worker column sends its two activation tiles to the
            // row. Reader and writer split the two corresponding weight rows.
            constexpr uint32_t ACT_VALID = 1;
            const uint32_t intermed_tile_bytes = cb_in0_down_full_obj.get_tile_size();
            for (uint32_t kb = 0; kb < num_blocks_d; ++kb) {
                const bool is_act_sender = (my_nt_d == kb);
                cb_in1_down_obj.reserve_back(d_in1_block_num_tiles);
                cb_in0_down_full_obj.reserve_back(d_in0_block_num_tiles);
                if (is_in1_sender) {
                    ++down_seq;
                    down_go_sem.set(down_seq);
                }
                if (!is_in1_sender) {
                    in1_valid_sem.set(0);
                    in1_ready_sem.up(noc, in1_sender_nx, in1_sender_ny, 1);
                }
                if (!is_act_sender) {
                    act_valid_sem.set(0);
                    const uint32_t sender_nx = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * kb + 0);
                    const uint32_t sender_ny = get_arg_val<uint32_t>(M_ROW_NOC_RT_OFFSET + 2 * kb + 1);
                    act_ready_sem.up(noc, sender_nx, sender_ny, 1);
                }
                if (is_in1_sender) {
                    in1_ready_sem.wait(in1_num_receivers);
                    in1_ready_sem.set(0);
                    uint32_t l1_w = cb_in1_down_obj.get_write_ptr();
                    const uint32_t in1_block_start = l1_w;
                    for (uint32_t k = 0; k < down_split_k; ++k) {
                        const uint32_t row = kb * in0_block_w_d + k;
                        if (row < K_down_tiles) {
                            Weights::read_d(noc_read, down_acc, local_expert_id, my_nt_d, row, l1_w, down_tile_bytes);
                        }
                        l1_w += per_core_N_d * down_tile_bytes;
                    }
                    noc_read.async_read_barrier();
                    down_done_sem.wait_min(down_seq);
                    if (in1_num_receivers > 0) {
                        const uint32_t block_bytes = d_in1_block_num_tiles * down_tile_bytes;
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(in1_block_start),
                            cb_in1_down_obj,
                            block_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mcast_nx_start,
                             .noc_y_start = in1_mcast_ny_start,
                             .noc_x_end = in1_mcast_nx_end,
                             .noc_y_end = in1_mcast_ny_end},
                            /*linked=*/true);
                        noc.async_writes_flushed();
                        in1_valid_sem.set(IN1_VALID);
                        in1_valid_sem.set_multicast<NocOptions::DEFAULT>(
                            noc,
                            in1_mcast_nx_start,
                            in1_mcast_ny_start,
                            in1_mcast_nx_end,
                            in1_mcast_ny_end,
                            in1_num_receivers);
                    }
                }
                if (is_act_sender) {
                    const uint32_t re_act_tiles = per_core_M * in0_block_w_d;
                    cb_activated_obj.wait_front(act_tiles_max);
                    act_ready_sem.wait(GRID_X_NOC - 1);
                    act_ready_sem.set(0);
                    const uint32_t src_l1 = cb_activated_obj.get_read_ptr();
                    const uint32_t mcast_bytes = re_act_tiles * intermed_tile_bytes;
                    if (mcast_bytes > 0) {
                        noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                            CoreLocalMem<uint32_t>(src_l1),
                            cb_in0_down_full_obj,
                            mcast_bytes,
                            GRID_X_NOC,
                            {.offset_bytes = 0},
                            {.noc_x_start = in0_mcast_nx_start,
                             .noc_y_start = in0_mcast_ny_start,
                             .noc_x_end = in0_mcast_nx_end,
                             .noc_y_end = in0_mcast_ny_end},
                            /*linked=*/true);
                    }
                    noc.async_writes_flushed();
                    act_valid_sem.set(ACT_VALID);
                    act_valid_sem.set_multicast<NocOptions::MCAST_INCL_SRC>(
                        noc, in0_mcast_nx_start, in0_mcast_ny_start, in0_mcast_nx_end, in0_mcast_ny_end, GRID_X_NOC);
                    cb_activated_obj.pop_front(act_tiles_max);
                }
                if (!is_act_sender) {
                    act_valid_sem.wait(ACT_VALID);
                } else {
                    noc.async_write_barrier();
                }
                cb_in0_down_full_obj.push_back(d_in0_block_num_tiles);
                if (!is_in1_sender) {
                    in1_valid_sem.wait(IN1_VALID);
                }
                cb_in1_down_obj.push_back(d_in1_block_num_tiles);
            }
        }
    }
    noc.async_full_barrier();
}
