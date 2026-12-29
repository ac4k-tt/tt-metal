// SPDX-License-Identifier: Apache-2.0
#pragma once

// Block geometry and the LoFi H8 multiply MOP are set by the caller.
template <bool Helper = false, bool FinalRow = false>
static void stream_down(const splitk::ExpertBlock& block, CircularBuffer& activation, CircularBuffer& weights,
                        CircularBuffer& output) {
    using namespace splitk;
    constexpr uint32_t output_group = 2;
    constexpr uint32_t first_group = 0, end_group = 5;
    constexpr uint32_t tile_base = Helper ? 10 : 0;
    constexpr uint32_t weight_tiles_per_panel = output_tiles;
    // Four independent 8-row fragments share one 32-row DST tile. Four DST
    // columns cover the first sixteen output tiles, four more cover the last four.
    constexpr uint32_t destination = FinalRow ? cb_terminal_fp32 : cb_output;
    output.reserve_back(output_tiles);
    state_configure<Operand::PACK>(destination, __LINE__);
    MATH((llk_math_reconfig_remap(true)));
#ifdef TRISC_PACK
    constexpr uint32_t output_id = destination;
#if   defined(OWNED_Y_SHARD)
    // Intermediate BF16 slot rows keep their full 640-column stride and half-column offset.
    constexpr bool local_y_half = FinalRow;
#else
    constexpr bool local_y_half = false;
#endif
    constexpr uint32_t pack_width_tiles = local_y_half ? output_tiles / 2 : output_tiles;
    constexpr uint32_t pack_tile_base = local_y_half ? 0 : tile_base;
    const uint32_t token_count = get_arg_val<uint32_t>(4);
    uint32_t base = get_local_cb_interface(output_id).fifo_wr_ptr - 1;
    if constexpr (FinalRow) {
        if constexpr (!Helper || local_y_half) {
            constexpr uint32_t target_arg = 25 + 2 * get_compile_time_arg_val(0) * banks;
            const uint32_t row = source_row(block.hits[0]);
            const uint32_t address = get_arg_val<uint32_t>(target_arg) + row * pack_width_tiles * 32 * sizeof(float);
            base = (address >> 4) - 1;
        }
    }
#ifndef H8_DRAM_RETURN
    else if (!Helper && can_pack_down_to_slots(block, token_count)) {
        const uint32_t hit = block.hits[0];
        const uint32_t page = source_slot(hit) * token_count + source_row(hit);
        base = ((get_arg_val<uint32_t>(3) + page * 1280) >> 4) - 1;
    }
#endif
    llk_pack_reconfig_data_format<DST_ACCUM_MODE>(output_id);
    _llk_pack_untilize_init_<output_group, pack_width_tiles, false, 32, false>(pack_src_format[output_id],
                                                                           pack_dst_format[output_id], block.rows, 2);
    llk_init_packer_dest_offset_registers<PackMode::Untilize, false>(output_id);
#endif
    tile_regs_acquire();
    for (uint32_t j = 0; j < columns; ++j) {
        activation.wait_front(j + 1);
        weights.wait_front((j + 1) * weight_tiles_per_panel);
        for (uint32_t n = first_group * output_group; n < end_group * output_group; n += output_group) {
            constexpr uint32_t span = output_group;
#ifdef TRISC_UNPACK
            const uint32_t global_n = tile_base + n;
            const uint32_t tile = (global_n / 4 * columns + j) * 4 + global_n % 4;
            matmul_block(cb_activation, cb_down_weights, j, tile, 0, false, span, 1, 1);
#endif
#ifdef TRISC_MATH
            const uint32_t g = n / output_group;
            const uint32_t offset = g == 4 ? 256 : (g / 2) * 32 + (g % 2) * 8;
            for (uint32_t col = 0; col < span; ++col) {
                const uint32_t dst_col = col;
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base() + offset + dst_col * 64);
                ckernel_template::run();
            }
            TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
#endif
        }
    }
    tile_regs_commit();
    tile_regs_wait();
#ifdef TRISC_PACK
    // Five groups occupy four H8 fragments in each of tiles 0..3,
    // followed by the first H8 fragment of each of tiles 4..7.
    for (uint32_t g = first_group; g < end_group; ++g) {
        program_packer_destination(base + (pack_tile_base + g * output_group) * (32 * datum_size_in_bytes(pack_dst_format[output_id]) / 16));
        const uint32_t tile = g == 4 ? 4 : 0;
        // LLK 0.28.2 uses CH0 Z for the next tile, CH1 Y for the L1 row.
        // The two lower faces begin at physical row 32 of a full DST tile.
        const uint32_t y = ((g / 2) % 2) * 32 + (g % 2) * 8;
        TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, p_cfg::WRCFG_32b, PCK0_ADDR_CTRL_XY_REG_1_Xstride_ADDR32);
        TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
        TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, tile);
        TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b1011);
        TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Y, y);
        ckernel::ckernel_template::run();
    }
#ifdef MOE_WINDOW_ARG
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
#endif
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b1010);
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, PCK0_ADDR_CTRL_XY_REG_1_Xstride_ADDR32);
#ifdef MOE_WINDOW_ARG
    set_dst_write_addr(0);
#endif
#endif
    tile_regs_release();
    pack_untilize_uninit(destination);
    output.push_back(output_tiles);
    weights.pop_front(columns * weight_tiles_per_panel);
}
