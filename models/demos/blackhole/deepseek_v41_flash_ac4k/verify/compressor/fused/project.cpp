// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack_untilize.h"
#include "api/debug/kernel_profiler.hpp"
void kernel_main() {
    constexpr uint32_t act = CP_U <= 2 ? 21 : 22;
    compute_kernel_hw_startup<SrcOrder::Reverse>(act, 23, 16);
    matmul_init(act, 23);
#if CP_ROW_PACK
    pack_untilize_dest_init<1>(16);
#endif
    cb_wait_front(18, 1);
    const uint32_t control = get_tile_address(18, 0);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control))
        return;
    cb_reserve_back(16, 1);
    tile_regs_acquire();
    if constexpr (CP_SERIAL) {
        cb_wait_front(act, 160);
        cb_wait_front(23, 160);
    }
    for (uint32_t i = 0; i < 160; i += CP_BURST) {
        cb_wait_front(act, i + CP_BURST);
        cb_wait_front(23, i + CP_BURST);
#ifdef TRISC_UNPACK
        if (!i) {
            DeviceZoneScopedN("CP_FIRST");
        }
        if (i == 80) {
            DeviceZoneScopedN("CP_MIDDLE");
        }
        if (i + CP_BURST == 160) {
            DeviceZoneScopedN("CP_LAST");
        }
#endif
        for (uint32_t k = i; k < i + CP_BURST; ++k) matmul_tiles(act, 23, k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
#if CP_ROW_PACK
    pack_untilize_dest<1, 1, false, false, 32, 0>(16);
#else
    pack_tile(0, 16);
#endif
    tile_regs_release();
    cb_push_back(16, 1);
}
