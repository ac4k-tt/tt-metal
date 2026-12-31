// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Specialized from the unmodified draft_kernels/xmm_compute.cpp. KT=160,
// NT=SW=1, KC=BW=32, L1ACC=0. Only the availability of X changes. Preserve
// all four FP32 partial spill/reloads, each in order before the next 32 terms.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t input = 10, weights = 11, partial = 12, output = 13;
    constexpr uint32_t block = 32, count = 5;
    compute_kernel_hw_startup<SrcOrder::Reverse>(input, weights, partial);
    matmul_block_init(input, weights, 0, 1, 1, block);
    CircularBuffer x(input), w(weights), spill(partial), out(output);
    for (uint32_t b = 0; b < count; ++b) {
        x.wait_front((b + 1) * block);
        w.wait_front(block);
        tile_regs_acquire();
        if (b > 0) {
            reconfig_data_format_srca(weights, partial);
            copy_init(partial);
            spill.wait_front(1);
            copy_block(partial, 0, 0, 1);
            spill.pop_front(1);
            reconfig_data_format_srca(partial, weights);
            matmul_block_init(input, weights, 0, 1, 1, block);
        }
        for (uint32_t k = 0; k < block; ++k) {
            matmul_block(input, weights, b * block + k, k, 0, 0, 1, 1, block);
        }
        tile_regs_commit();
        if (b + 1 == count) {
            out.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(output);
            pack_block(0, output, 1);
            tile_regs_release();
            out.push_back(1);
        } else {
            spill.reserve_back(1);
            tile_regs_wait();
            pack_block(0, partial, 1);
            tile_regs_release();
            spill.push_back(1);
        }
        w.pop_front(block);
    }
    x.pop_front(count * block);
}
