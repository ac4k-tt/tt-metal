// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"

// One otherwise idle L0 writer publishes physical (not compacted) rows.
// The first word holds all DP masks so idle groups can still take part in EP.
template <uint32_t CT, uint32_t A>
inline void publish_controls() {
    constexpr uint32_t slots = get_compile_time_arg_val(CT);
    static_assert(slots == 1 || slots == 2 || slots == 4);
    constexpr auto ca = TensorAccessorArgs<CT + 1>();
    constexpr auto aa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(A), 128);
    const auto attn = TensorAccessor(aa, get_common_arg_val<uint32_t>(A + 1), 128);
    const auto index = TensorAccessor(ia, get_common_arg_val<uint32_t>(A + 2), 32);
    const auto moe = TensorAccessor(ma, get_common_arg_val<uint32_t>(A + 3), 32);

    cb_reserve_back(0, 1);
    const uint32_t buf = get_write_ptr(0);
    const uint32_t idx = buf + 256, page = idx + slots * 64, plan = page + 128;
    noc_async_read(ctrl.get_noc_addr(1), buf, 128);
    noc_async_read(ctrl.get_noc_addr(2), buf + 128, 128);
    // Word 3 is the immutable TP rank, initialized once at graph creation.
    noc_async_read(index.get_noc_addr(0), idx, 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    const auto* pos = h + 32;
    const uint32_t rank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx)[3];
    auto* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    for (uint32_t i = 0; i < 32; ++i) {
        rows[i] = 0;
    }
    for (uint32_t u = 0; u < slots; ++u) {
        const uint32_t enabled = (h[2] >> u) & 1;
        const uint32_t n = enabled ? h[4 + u] & 255 : 0;
        const uint32_t limit = enabled ? pos[u] : 0;
        const uint32_t live = limit ? limit : n;
        rows[u] = enabled;
        rows[4 + u] = live;
        const uint32_t first = 8 + 6 * u;
        for (uint32_t j = 0; j < 6; ++j) {
            rows[first + j] = j < live ? pos[first + j] : 0xffffffffu;
        }

        auto* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx + u * 64);
        x[0] = enabled;
        x[1] = n;
        x[2] = enabled ? pos[first] : 0;
        x[3] = rank;
        x[4] = 0;
        x[5] = limit;
        x[6] = 0;
        x[7] = 0;
        noc_async_write(idx + u * 64, index.get_noc_addr(u), 32);
    }
    noc_async_write(page, attn.get_noc_addr(0), 128);
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
    const uint32_t groups = h[0], width = groups >> 16;
    for (uint32_t g = 0; g < 4; ++g) {
        const uint32_t mask = (groups >> (4 * g)) & 15;
        uint32_t lengths = 0;
        for (uint32_t u = 0; u < slots; ++u) {
            if (mask & (1u << u)) {
                lengths |= width << (8 * u);
            }
        }
        words[2 * g] = mask;
        words[2 * g + 1] = lengths;
    }
    noc_async_write(plan, moe.get_noc_addr(0), 32);
    noc_async_write_barrier();
}
