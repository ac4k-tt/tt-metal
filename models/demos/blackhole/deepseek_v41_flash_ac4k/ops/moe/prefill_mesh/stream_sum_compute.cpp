// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    static_assert(DST_ACCUM_MODE);
    constexpr uint32_t slots = get_compile_time_arg_val(0), packets = get_compile_time_arg_val(1);
    constexpr uint32_t values = 0, remote = 1, lengths = 6, output = 16, burst = 2;
    compute_kernel_hw_startup(values, remote, output);
    const uint32_t w = get_arg_val<uint32_t>(32);
    binop_with_scalar_tile_init();
    copy_init(values);
    for (uint32_t phase = 0; phase < 2; ++phase) {
        uint32_t consumed = 0;
        for (uint32_t step = 0; step < 32; ++step) {
            cb_wait_front(lengths, 1);
            const uint32_t sizes = read_tile_value(lengths, 0, 0);
            const uint32_t children = get_arg_val<uint32_t>(step);
            for (uint32_t j = 0; j < slots; ++j) {
                cb_reserve_back(output, burst);
                if (sizes) {
                    for (uint32_t r = 0; r < burst; ++r) {
                        const uint32_t row = j * burst + r;
                        const uint32_t n = (sizes >> (4 * row)) & 15;
                        cb_wait_front(values, 6);
                        for (uint32_t k = 0; k < n; ++k) {
                            const uint32_t scale = read_tile_value(lengths, 0, 1 + 6 * row + k);
                            pack_reconfig_l1_acc(k != 0);
                            tile_regs_acquire();
                            copy_tile(values, k, 0);
                            mul_unary_tile(0, scale);
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_tile<true>(0, output, r);
                            tile_regs_release();
                            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK));
                        }
                        cb_pop_front(values, 6);
                    }
                    pack_reconfig_l1_acc(1);
                }
                for (uint32_t child = 0; child < children; ++child) {
                    cb_wait_front(remote, burst);
                    if (sizes) {
                        tile_regs_acquire();
                        for (uint32_t r = 0; r < burst; ++r) {
                            copy_tile(remote, r, r);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t r = 0; r < burst; ++r) {
                            pack_tile<true>(r, output, r);
                        }
                        tile_regs_release();
                        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK));
                    }
                    cb_pop_front(remote, burst);
                    ++consumed;
                }
                pack_reconfig_l1_acc(0);
                cb_push_back(output, burst);
            }
            cb_pop_front(lengths, 1);
        }
        if (consumed < packets) {
            const uint32_t gap = (packets - consumed) * burst;
            cb_wait_front(remote, gap);
            cb_pop_front(remote, gap);
        }
    }
    // Only the token owner rounds the completed sum. Unpack FP32
    // directly into DEST, avoiding a TF32 intermediate in the tilizer.
    if (w < (slots == 1 ? 5 : 25)) {
        constexpr uint32_t final_rows = 9, cast = 11, tilized = 10;
        cb_wait_front(final_rows, 32);
        reconfig_data_format_srca(final_rows);
        copy_init(final_rows);
        pack_reconfig_data_format(cast);
        cb_reserve_back(cast, 32);
        for (uint32_t b = 0; b < 32; b += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(final_rows, b + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, cast);
            }
            tile_regs_release();
        }
        cb_pop_front(final_rows, 32);
        cb_push_back(cast, 32);
        compute_kernel_lib::tilize<32, cast, tilized>(1);
    }
}
