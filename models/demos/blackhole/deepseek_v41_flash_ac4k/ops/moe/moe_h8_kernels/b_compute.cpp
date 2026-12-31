// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#define ALL_SINGLE_FACE 0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/moe_gpt/device/kernels/swiglu_sfpu.h"
#include "splitk_layout.h"


#ifdef TRISC_MATH
namespace ckernel::sfpu {
// VectorMode::R visits the top-left and top-right 16-column faces. Each
// DST index holds four rows of eight even or odd columns. Tile row
// 8*(bank % 4) + t keeps token t in the same lane in every bank. The lower
// face pair starts 16 indices after the upper pair.
template <uint32_t Steps, bool Finish>
inline void sum_four_bank_rows(uint32_t gate_tile, uint32_t up_tile, uint32_t out_tile) {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < Steps; ++i) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile * 32 + i];
        sfpi::vFloat up = sfpi::dst_reg[up_tile * 32 + i];
        constexpr uint32_t first = Finish ? 0 : 1;
#pragma GCC unroll 4
        for (uint32_t bank = first; bank < 4; ++bank) {
            const uint32_t offset = (bank / 2) * 16 + (bank % 2) * 4 + i;
            constexpr uint32_t group_base = Finish ? 2 : 0;
            sfpi::vFloat g = sfpi::dst_reg[(gate_tile + group_base) * 32 + offset];
            sfpi::vFloat u = sfpi::dst_reg[(up_tile + group_base) * 32 + offset];
            gate = gate + g;
            up = up + u;
        }
        sfpi::dst_reg[out_tile * 32 + i] = gate;
        sfpi::dst_reg[up_tile * 32 + i] = up;
    }
}
template <uint32_t Steps, bool Dense=false>
inline void reduce_bank_rows_and_activate(uint32_t gate_tile, uint32_t up_tile, uint32_t out_tile) {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < Steps; ++i) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile * 32 + i];
        sfpi::vFloat up = sfpi::dst_reg[up_tile * 32 + i];
#pragma GCC unroll 7
        for (uint32_t bank = 1; bank < 8; ++bank) {
            // Banks 4..7 occupy the second Gate/Up tile pair.
            const uint32_t offset = Dense ? (bank/4)*16+(bank%4)*2+i :
                (bank / 4) * 64 + ((bank % 4) / 2) * 16 + (bank % 2) * 4 + i;
            sfpi::vFloat g = sfpi::dst_reg[gate_tile * 32 + offset];
            sfpi::vFloat u = sfpi::dst_reg[up_tile * 32 + offset];
            gate = gate + g;
            up = up + u;
        }
        v_if(gate > 10.0f) { gate = 10.0f; } v_endif;
        v_if(up > 10.0f) { up = 10.0f; } v_endif;
        v_if(up < -10.0f) { up = -10.0f; } v_endif;
        sfpi::vFloat glu = gate * _swiglu_sigmoid_<true>(gate);
        sfpi::dst_reg[out_tile * 32 + i] = up * glu;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
struct MoeClamp {
    static constexpr float alpha = 1.0f;
    static constexpr float clamp_limit = 10.0f;
};

// Two adjacent Blackhole SFPU steps cover both column parities of four
// rows in one 16x16 face.
template <uint32_t Rows> inline void accumulate_partial(uint32_t sum, uint32_t term) {
    if constexpr (Rows <= 16) {
        constexpr int steps = Rows <= 4 ? 2 : Rows <= 8 ? 4 : 8;
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, steps, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            sum, term, sum, VectorMode::R)));
    } else {
        add_binary_tile(sum, term, sum);
    }
}

template <uint32_t Rows> inline void apply_swiglu() {
    MATH((llk_math_eltwise_binary_sfpu_swiglu_init()));
    if constexpr (Rows <= 16) {
        constexpr int steps = Rows <= 4 ? 2 : Rows <= 8 ? 4 : 8;
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_swiglu,
            (DST_ACCUM_MODE, steps, MoeClamp, false), 0, 1, 0, VectorMode::R)));
    } else {
        MATH((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE, MoeClamp, false>(0, 1, 0)));
    }
}
}  // namespace

template <uint32_t Rows> static void reduce_and_activate(CircularBuffer& inbox, CircularBuffer& activation) {
    using namespace splitk;
    copy_init(cb_inbox);
    const uint32_t first_panel = get_arg_val<uint32_t>(6);
    for (uint32_t j = first_panel; j < columns; j += owner_panel_step) {
        inbox.wait_front(stream_reduce ? 2 : 2 * banks);
        tile_regs_acquire();
        copy_tile(cb_inbox, 0, 0);
        copy_tile(cb_inbox, 1, 1);
        add_binary_tile_init();
        for (uint32_t src = 1; src < banks; ++src) {
            if constexpr (stream_reduce) {
                inbox.wait_front(2 * (src + 1));
            }
            copy_tile(cb_inbox, 2 * src, 2);
            accumulate_partial<Rows>(0, 2);
            copy_tile(cb_inbox, 2 * src + 1, 2);
            accumulate_partial<Rows>(1, 2);
        }
        apply_swiglu<Rows>();
        tile_regs_commit();
        activation.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_reduced);
        tile_regs_release();
        activation.push_back(1);
        inbox.pop_front(2 * banks);
    }
}

template <uint32_t Rows,bool OneFace=false> static void reduce_packed_rows(CircularBuffer& inbox, CircularBuffer& activation) {
    using namespace splitk;
    copy_init(cb_inbox);
    for (uint32_t j = get_arg_val<uint32_t>(6); j < columns; j += owner_panel_step) {
        constexpr bool dense=false;
        inbox.wait_front(dense?panel_pages:2);
        tile_regs_acquire();
        copy_tile(cb_inbox, 0, 0);
        copy_tile(cb_inbox, 1, 1);
        if constexpr(!dense){
            inbox.wait_front(panel_pages);
            copy_tile(cb_inbox,2,2);
            copy_tile(cb_inbox,3,3);
        }
        constexpr uint32_t steps = Rows <= 4 ? 2 : 4;
        MATH((llk_math_eltwise_binary_sfpu_swiglu_init()));
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, reduce_bank_rows_and_activate,
            (steps,dense), 0, 1, 0, OneFace?VectorMode::None:VectorMode::R)));
        tile_regs_commit();
        activation.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_reduced);
        tile_regs_release();
        activation.push_back(1);
        inbox.pop_front(panel_pages);
    }
}

#include "route_loop.h"

#if defined(STREAM_EXPERTS) && !defined(PANEL_COMPUTE)
#include "stream_down.h"
#endif

static void run_block(const splitk::ExpertBlock& block) {
    using namespace splitk;
    CircularBuffer inbox(cb_inbox), activation(cb_activation), weights(cb_down_weights), output(cb_output);
    CircularBuffer reduced(cb_reduced);
#if defined(STREAM_EXPERTS) && !defined(PANEL_COMPUTE)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_activation, cb_down_weights, cb_output);
#else
    compute_kernel_hw_startup(cb_inbox, cb_reduced);
    if (block.rows <= 4) {
        reduce_packed_rows<4>(inbox, reduced);
    } else if (block.rows <= 8) {
        reduce_packed_rows<8>(inbox, reduced);
    } else if (block.rows <= 16) {
        reduce_and_activate<16>(inbox, reduced);
    } else {
        reduce_and_activate<32>(inbox, reduced);
    }

#endif
#ifdef PANEL_COMPUTE
    return;
#else
    reconfig_data_format_srca(cb_down_weights);
    reconfig_data_format_srcb(cb_activation);
    pack_reconfig_data_format(cb_output);
    // A and W retain their full 32x32 tile geometry in L1 and the unpacker.
    // For at most eight rows, the two upper faces of SrcB provide every
    // live activation. The native H8 MOP uses four LoFi MVMULs per tile.
    constexpr uint32_t output_group = 2;
    static_assert(columns == 9 && output_tiles * 32 == 640 && output_tiles % output_group == 0);
    state_configure(cb_down_weights, cb_activation, __LINE__);
    UNPACK((llk_unpack_AB_matmul_init(cb_activation, cb_down_weights, false, output_group, 1, 1)));
#ifdef TRISC_MATH
    if (block.rows <= 8) {
        _llk_math_matmul_init_<MATH_FIDELITY, MM_THROTTLE>(8, 32, 32, 32, true, false, output_group, 1);
    } else {
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(cb_activation, cb_down_weights, false, output_group, 1);
    }
    throttled_mop_status = 0;
#endif
    constexpr uint32_t upper_row = PAIRED_DOWN_READERS;
    if (get_absolute_logical_y() == upper_row) {
        stream_down<true>(block, activation, weights, output);
    } else {
        stream_down<false>(block, activation, weights, output);
    }
    activation.pop_front(columns);
#endif
}


void kernel_main() {
    splitk::for_each_block(run_block);
}
