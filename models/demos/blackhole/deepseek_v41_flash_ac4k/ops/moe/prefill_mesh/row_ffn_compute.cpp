// SPDX-License-Identifier: Apache-2.0
// Each dot product stays in FP32 DEST across all K panels. The only
// activation quantization is the BFP8_B gate product consumed by Down.
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/clamped_silu_glu.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t x = 0, gate = 1, up = 2, down = 3, active = 6, result = 9, joined = 12, metadata = 15;
constexpr uint32_t height = get_compile_time_arg_val(0);
static_assert(DST_ACCUM_MODE && height <= 3);
constexpr bool row_mop = true;

inline void project(uint32_t m) {
    reconfig_data_format(gate, x);
    matmul_block_init<row_mop>(x, gate, 0, 1, m, 16);
    pack_reconfig_data_format(active);
    cb_reserve_back(active, height);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 10; ++b) {
        cb_wait_front(x, height * 16);
        cb_wait_front(gate, 16);
        cb_wait_front(up, 16);
        matmul_block_k<row_mop>(x, gate, 0, 0, 0, 0, 1, m, 16, 16, 1);
        matmul_block_k<row_mop>(x, up, 0, 0, m, 0, 1, m, 16, 16, 1);
        cb_pop_front(x, height * 16);
        cb_pop_front(gate, 16);
        cb_pop_front(up, 16);
    }
    for (uint32_t r = 0; r < m; ++r) {
        clamped_silu_glu_tile(r, m + r, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < m; ++r) {
        pack_tile(r, active);
    }
    tile_regs_release();
    cb_push_back(active, height);
}

inline void contract(uint32_t m) {
    constexpr uint32_t ct = 4;
    reconfig_data_format(down, joined);
    matmul_block_init<row_mop>(joined, down, 0, ct, 1, 2);
    pack_reconfig_data_format(result);
    pack_untilize_dest_init<ct, 20>(result);
    cb_wait_front(joined, height * 10);
    cb_wait_front(down, 200);
    for (uint32_t r = 0; r < m; ++r) {
        cb_reserve_back(result, 20);
        for (uint32_t col = 0; col < 20; col += ct) {
            tile_regs_acquire();
            for (uint32_t b = 0; b < 5; ++b) {
                const uint32_t offset = (b * height + r) * 2;
                matmul_block_k<row_mop>(joined, down, offset, 40 * b + col, 0, 0, ct, 1, 2, b == 4 ? 1 : 2, 20);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<ct, 20>(result, 1, col / ct);
            tile_regs_release();
        }
        cb_push_back(result, 20);
    }
    cb_pop_front(joined, height * 10);
    cb_pop_front(down, 200);
    pack_untilize_uninit(result);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(x, gate, active);
    clamped_silu_glu_tile_init();
    cb_wait_front(metadata, 1);
    const uint32_t jobs = read_tile_value(metadata, 0, 0);
    const uint32_t col = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < jobs; ++i) {
        const uint32_t m = (read_tile_value(metadata, 0, 16 + 3 * i) + 31) / 32;
        project(m);
        if (col < 8) {
            contract(m);
        } else {
            cb_wait_front(joined, height * 10);
            cb_wait_front(down, 200);
            cb_pop_front(joined, height * 10);
            cb_pop_front(down, 200);
        }
    }
}
