// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Adapted from the unified_routed_expert_ffn dataflow for AC4K's shared
// EP4 weights. One packed Gate/Up tensor and one Down tensor hold all experts.
#include "ep4_weights.hpp"

using namespace ac4k::prefill;

void kernel_main() {
    Noc noc;
    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t my_mt = get_arg_val<uint32_t>(0);
    const uint32_t my_nt_d = get_arg_val<uint32_t>(1);

    const uint32_t my_nt_gu = my_nt_d;
    const bool is_up_sender = get_arg_val<uint32_t>(2) != 0;
    // NoC 1 traverses the multicast rectangle in reverse.
    const uint32_t in1_mc_nx_start = get_arg_val<uint32_t>(5);
    const uint32_t in1_mc_ny_start = get_arg_val<uint32_t>(6);
    const uint32_t in1_mc_nx_end = get_arg_val<uint32_t>(3);
    const uint32_t in1_mc_ny_end = get_arg_val<uint32_t>(4);
    constexpr uint32_t in1_num_receivers = adaptive_chunk::kGridY - 1;
    constexpr uint32_t dst_M_tiles = get_named_compile_time_arg_val("dst_m_tiles");
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto up_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    CircularBuffer cb_out_buf(cb_out);
    CircularBuffer cb_counts_scratch_buf(cb_counts_scratch);
    CircularBuffer cb_idx_scratch_buf(cb_idx_scratch);
    CircularBuffer cb_start_scratch_buf(cb_start_scratch);
    const uint32_t out_tile_bytes = cb_out_buf.get_tile_size();

    const auto out_acc = TensorAccessor(out_args, output_addr, out_tile_bytes);
    cb_counts_scratch_buf.wait_front(1);
    cb_idx_scratch_buf.wait_front(1);
    const volatile tt_l1_ptr uint32_t* counts_ptr =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_counts_scratch_buf.get_read_ptr());
    const uint32_t idx_l1 = cb_idx_scratch_buf.get_read_ptr();
    const volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(idx_l1);

    cb_start_scratch_buf.wait_front(1);
    const uint32_t start_l1 = cb_start_scratch_buf.get_read_ptr();
    const volatile tt_l1_ptr uint32_t* start_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(start_l1);
    Noc noc_up(1);
    const uint32_t up_tile_bytes = get_tile_size(cb_in1_up);
    Semaphore<> up_go_sem(up_go_sem_id);
    Semaphore<> up_done_sem(up_done_sem_id);
    uint32_t up_seq = 0;
    const uint32_t down_tile_bytes = get_tile_size(cb_in1_down);
    uint32_t down_seq = 0;

    Semaphore<> down_go_sem(down_go_sem_id);
    Semaphore<> down_done_sem(down_done_sem_id);
    Semaphore<> in1_ready_sem(in1_ready_sem_id);
    Semaphore<> in1_valid_sem(in1_valid_sem_id);
    Semaphore<> mcast_go_sem(mcast_go_sem_id);
    Semaphore<> mcast_done_sem(mcast_done_sem_id);
    const auto up_acc = TensorAccessor(up_args, get_common_arg_val<uint32_t>(1), up_tile_bytes);
    const auto down_acc = TensorAccessor(down_args, get_common_arg_val<uint32_t>(2), down_tile_bytes);
    uint32_t mc_seq = 0;
    for (uint32_t local_expert_id = 0; local_expert_id < experts_per_chip; ++local_expert_id) {
        const uint32_t global_expert_id = idx_ptr[local_expert_id];

        const uint32_t count_value = counts_ptr[global_expert_id];
        const uint32_t count_tiles_raw = (count_value + TILE_HEIGHT - 1) / TILE_HEIGHT;
        const uint32_t count_tiles =
            adaptive_chunk::clamp_count_tiles(count_tiles_raw, chunk_M_max, num_chunks_max, M_tiles_full);
        ASSERT(count_tiles == count_tiles_raw);
        const uint32_t effective_chunks = adaptive_chunk::num_chunks(count_tiles, chunk_M_max);
        const uint32_t row_offset_tiles = start_ptr[global_expert_id] / TILE_HEIGHT;
        for (uint32_t chunk = 0; chunk < effective_chunks; ++chunk) {
            // Only one sender per column reads weights. The reader reserves the
            // two slots and signals this processor before each asynchronous transfer.
            if (is_up_sender) {
                constexpr uint32_t kUpNumSlots = 2;
                CircularBuffer cb_in1_up_buf(cb_in1_up);
                const uint32_t up_slot_bytes = g_in1_block_num_tiles * up_tile_bytes;
                for (uint32_t kb = 0; kb < num_blocks_gu; ++kb) {
                    ++up_seq;
                    up_go_sem.wait_min(up_seq);
                    const uint32_t up_slot_offset = ((up_seq - 1) % kUpNumSlots) * up_slot_bytes;
                    uint32_t l1_w_up = cb_in1_up_buf.get_write_ptr() + up_slot_offset;
                    for (uint32_t k = 0; k < in0_block_w_gu; ++k) {
                        Weights::read_gu(
                            noc_up,
                            up_acc,
                            1,
                            local_expert_id,
                            my_nt_gu,
                            kb * in0_block_w_gu + k,
                            per_core_N_gu,
                            l1_w_up,
                            up_tile_bytes);
                        l1_w_up += per_core_N_gu * up_tile_bytes;
                    }
                    noc_up.async_read_barrier();
                    up_done_sem.set(up_seq);
                    if constexpr (writer_mcasts_in1) {
                        ++mc_seq;
                        mcast_go_sem.wait_min(mc_seq);
                        in1_ready_sem.wait(in1_num_receivers);
                        in1_ready_sem.set(0);
                        CircularBuffer cb_in1_gate_buf(cb_in1_gate);
                        const uint32_t gate_tile_bytes = get_tile_size(cb_in1_gate);
                        const uint32_t gate_slot_bytes = g_in1_block_num_tiles * gate_tile_bytes;
                        const uint32_t gate_slot_offset = ((up_seq - 1) % kUpNumSlots) * gate_slot_bytes;
                        noc_up.async_write_multicast(
                            CoreLocalMem<uint32_t>(cb_in1_gate_buf.get_write_ptr() + gate_slot_offset),
                            cb_in1_gate_buf,
                            gate_slot_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mc_nx_start,
                             .noc_y_start = in1_mc_ny_start,
                             .noc_x_end = in1_mc_nx_end,
                             .noc_y_end = in1_mc_ny_end,
                             .offset_bytes = gate_slot_offset},
                            /*linked=*/true);
                        noc_up.async_write_multicast(
                            CoreLocalMem<uint32_t>(cb_in1_up_buf.get_write_ptr() + up_slot_offset),
                            cb_in1_up_buf,
                            up_slot_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mc_nx_start,
                             .noc_y_start = in1_mc_ny_start,
                             .noc_x_end = in1_mc_nx_end,
                             .noc_y_end = in1_mc_ny_end,
                             .offset_bytes = up_slot_offset},
                            /*linked=*/true);
                        noc_up.async_writes_flushed();
                        in1_valid_sem.set(1);
                        in1_valid_sem.set_multicast<NocOptions::DEFAULT>(
                            noc_up, in1_mc_nx_start, in1_mc_ny_start, in1_mc_nx_end, in1_mc_ny_end, in1_num_receivers);
                        mcast_done_sem.set(mc_seq);
                    }
                }
                constexpr uint32_t kDownNumSlots = 2;
                CircularBuffer cb_in1_down_buf(cb_in1_down);
                const uint32_t down_cb_base = cb_in1_down_buf.get_write_ptr();
                const uint32_t down_slot_bytes = d_in1_block_num_tiles * down_tile_bytes;
                for (uint32_t kb = 0; kb < num_blocks_d; ++kb) {
                    ++down_seq;
                    down_go_sem.wait_min(down_seq);
                    uint32_t l1_w = down_cb_base + ((down_seq - 1) % kDownNumSlots) * down_slot_bytes +
                                    down_split_k * per_core_N_d * down_tile_bytes;
                    for (uint32_t k = down_split_k; k < in0_block_w_d; ++k) {
                        const uint32_t row = kb * in0_block_w_d + k;
                        if (row < K_down_tiles) {
                            Weights::read_d(noc_up, down_acc, local_expert_id, my_nt_d, row, l1_w, down_tile_bytes);
                        }
                        l1_w += per_core_N_d * down_tile_bytes;
                    }
                    noc_up.async_read_barrier();
                    down_done_sem.set(down_seq);
                }
            }
            const uint32_t per_core_M = adaptive_chunk::per_core_M_for_chunk(chunk, count_tiles, chunk_M_max);
            const uint32_t row0 = chunk * chunk_M_max + my_mt * per_core_M;
            const uint32_t col0 = my_nt_d * per_core_N_d;

            // Compute emits one 1 x 5 subblock at a time, including padded rows.
            // Drain all subblocks, but only write real expert tiles into the dispatch buffer.
            for (uint32_t sb_m = 0; sb_m < per_core_M_max; ++sb_m) {
                const uint32_t row = row0 + sb_m;
                const uint32_t dst_row = row_offset_tiles + row;
                for (uint32_t sb_n = 0; sb_n < per_core_N_d; sb_n += d_out_subblock_w) {
                    cb_out_buf.wait_front(d_out_subblock_w);
                    if (sb_m < per_core_M && row < count_tiles) {
                        ASSERT(dst_row < dst_M_tiles);
                        if (dst_row < dst_M_tiles) {
                            const uint32_t tile_base = dst_row * N_down_tiles_full + col0 + sb_n;
                            for (uint32_t j = 0; j < d_out_subblock_w; ++j) {
                                noc.async_write(
                                    cb_out_buf,
                                    out_acc,
                                    out_tile_bytes,
                                    {.offset_bytes = j * out_tile_bytes},
                                    {.page_id = tile_base + j});
                            }
                        }
                    }
                    noc.async_writes_flushed();
                    cb_out_buf.pop_front(d_out_subblock_w);
                }
            }
        }
    }
    noc.async_write_barrier();
    noc_up.async_atomic_barrier();
    noc_up.async_write_barrier();
}
