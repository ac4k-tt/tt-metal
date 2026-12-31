// SPDX-License-Identifier: Apache-2.0
// Full-sync FP32 Dest holds up to eight output tiles for one pass
// until the last K block. Only the populated prefix of a slot is unpacked.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
#include "worker_id.h"
#include "weight_halves.h"
#include "projection_control.h"
#include "live_packet.h"

void kernel_main() {
    constexpr uint32_t w0 = 12;
#ifdef ENGRAM_K3TILE
    static_assert(get_compile_time_arg_val(0) == 24);
    const LivePacket<4> layout{engram_control::wait_layout()};
    const bool half_tile = layout.short_operand();
    const uint32_t e0 = half_tile ? 21 : 14, out = half_tile ? 23 : 16;
    const uint32_t span = half_tile ? 2 : 1;
#else
    constexpr uint32_t e0 = 14, out = 16, span = 1;
#endif
    const uint32_t id = engram::projection();
    // The output CB always advances by its original physical pitch.
    const uint32_t capacity = engram::Halves::width(id);
    constexpr uint32_t rows = 4;
    const uint32_t e_pages = rows * span;
    const uint32_t passes = engram::Halves::passes(id);
    const uint32_t slot = rows * capacity;
    compute_kernel_hw_startup<SrcOrder::Reverse>(e0, w0, out);
    // All three threads read the same semaphore before the first DST
    // acquisition. The idle gate path consumes no projection output.
#ifdef ENGRAM_K3TILE
    if (layout.empty())
        return;
#else
    if (LivePacket<get_compile_time_arg_val(0) / 6>{engram_control::wait_layout()}.empty())
        return;
#endif
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t width = capacity;
        matmul_block_init(e0, w0, 0, width, 1, 1);
        tile_regs_acquire();
        constexpr uint32_t phases = 192 / rows;
        // Read the original sequence of matched E and W blocks. Shifts
        // change only which ring supplies the operands of a given phase.
        for (uint32_t p = 0; p < phases; ++p) {
            uint32_t path = p & 1;
            const uint32_t e = e0 + path, w = w0 + path;
            const uint32_t e_start = passes == 1 ? 0 : engram::Halves::cached(p, pass) * e_pages;
            if (pass == 0)
                cb_wait_front(e, e_start + e_pages);
            constexpr uint32_t w_start = 0;
            cb_wait_front(w, slot);
            for (uint32_t k = 0; k < rows; ++k) {
                matmul_block(e, w, e_start + k, w_start + k * width, 0, false, width, 1, 1);
            }
            // Worker 24 owns a ring. Its W pop also releases the E slot.
            if (passes == 1)
                cb_pop_front(e, e_pages);
            cb_pop_front(w, slot);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(out, capacity * span);
        for (uint32_t col = 0; col < width; ++col) pack_tile(col, out);
        cb_push_back(out, capacity * span);
        tile_regs_release();
    }
}
