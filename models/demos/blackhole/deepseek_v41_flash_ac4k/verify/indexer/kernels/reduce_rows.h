// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

#include "clear_scratch.h"
#include "gate_unpack.h"
#include "short_gate_issue.h"

template <uint32_t sources, uint32_t gate>
inline void reduce_rows() {
    constexpr uint32_t in = 14, out = 16;
    cb_wait_front(5, 1);
    auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ckernel::get_tile_address(5, 0));
    const uint32_t rounds = meta[0], rows = meta[1];
    if (!rounds)
        return;
    cb_wait_front(gate, sources * 6);
    matmul_block_init(gate, in, 0, 4, 1, rows);
#ifdef INDEXER_UNPACK_GATE
    indexer::record_gate_unpack();
#endif
    pack_untilize_dest_init<4, 4>(out);
    for (uint32_t i = 0; i < rounds; ++i) {
        for (uint32_t p = 0; p < sources; ++p) {
            cb_wait_front(in, 24);
            if (i < meta[16 + 8 * p]) {
                tile_regs_acquire();
#ifdef INDEXER_UNPACK_GATE
                indexer::unpack_gate(gate, in, rows, 6 * p);
#else
                for (uint32_t r = 0; r < rows; ++r) {
#ifdef INDEXER_SHORT_MATH
                    state_configure(in, gate, __builtin_LINE());
                    if (!issue_throttled_gate<4>())
                        llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, 4, 1);
#else
                    matmul_block(gate, in, 6 * p + r, r * 4, 0, 0, 4, 1, rows);
#endif
                }
#endif
                tile_regs_commit();
                cb_reserve_back(out, 4);
                tile_regs_wait();
                pack_untilize_dest<4, 4>(out);
                tile_regs_release();
                cb_push_back(out, 4);
            }
            cb_pop_front(in, 24);
        }
    }
}
