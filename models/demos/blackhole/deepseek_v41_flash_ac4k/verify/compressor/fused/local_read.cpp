// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

// Input produced by AttnFront in tiled L1. Each relay reads the
// same h once, but on NoC only. No temporary DRAM or common sender.
void kernel_main() {
    constexpr auto ha = TensorAccessorArgs<0>();
    constexpr auto ca = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    const auto h = TensorAccessor(ha, get_common_arg_val<uint32_t>(0), 2048);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(1), 32);
    cb_reserve_back(18, 1);
    const uint32_t tmp = get_write_ptr(18);
    constexpr uint32_t act = CP_U <= 2 ? 21 : 22;
    constexpr uint32_t size = CP_U <= 2 ? 1024 : 2048;
    cb_reserve_back(act, 160);
    const uint32_t dst = get_write_ptr(act);
    if constexpr (CP_RATIO == 1)
        noc_async_read_set_trid(1);
    for (uint32_t u = 0; u < CP_U; ++u) noc_async_read(ctrl.get_noc_addr(u), tmp + u * 64, 32);
    if constexpr (CP_RATIO == 1)
        noc_async_read_set_trid(0);
    for (uint32_t k = 0; k < 5; ++k) noc_async_read_one_packet(h.get_noc_addr(k), dst + k * size, size);
    if constexpr (CP_RATIO == 1) {
        noc_async_read_barrier_with_trid(1);
    } else {
        noc_async_read_barrier();
    }
    invalidate_l1_cache();
    uint32_t live = 0;
    for (uint32_t u = 0; u < CP_U; ++u) live += cp::length(reinterpret_cast<cp::Word*>(tmp + 64 * u));
    *reinterpret_cast<cp::Word*>(tmp) = live;
    cb_push_back(18, 1);
    if constexpr (CP_RATIO == 1)
        noc_async_read_barrier();
    if (!live)
        return;
    cb_push_back(act, 5);
    DeviceZoneScopedN("CP_H_LOAD");
    constexpr uint32_t depth = 4;
    for (uint32_t i = 1; i < 32; ++i) {
        noc_async_read_set_trid(1 + i % depth);
#pragma GCC unroll 5
        for (uint32_t j = 0; j < 5; ++j) {
            const uint32_t k = i * 5 + j;
            noc_async_read_one_packet(h.get_noc_addr(k), dst + k * size, size);
        }
        if (i >= depth) {
            noc_async_read_barrier_with_trid(1 + (i + 1) % depth);
            cb_push_back(act, 5);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(act, 15);
}
