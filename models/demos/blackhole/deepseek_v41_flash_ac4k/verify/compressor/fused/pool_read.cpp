// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

void kernel_main() {
    constexpr auto ca = TensorAccessorArgs<0>();
    constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 32);
    const auto prev = TensorAccessor(pa, get_common_arg_val<uint32_t>(1), 4096);
    const uint32_t col = get_arg_val<uint32_t>(0);
    cb_reserve_back(0, 4);
    const uint32_t base = get_write_ptr(0), tmp = get_write_ptr(18);
    for (uint32_t u = 0; u < CP_U; ++u) noc_async_read(ctrl.get_noc_addr(u), tmp + u * 64, 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    bool live = false;
    for (uint32_t u = 0; u < CP_U; ++u) live |= cp::length(reinterpret_cast<cp::Word*>(tmp + u * 64)) != 0;
    // The first word is still needed below. Publish after consuming it.
    if (!live) {
        cp::publish(false);
        return;
    }
    auto face = [](uint32_t t, uint32_t h) { return cp::face(t) * 2 + h * 1024; };
    // Only first rows are owned here. Projection writes the remaining
    // predecessor rows into disjoint addresses, even across a face boundary.
    for (uint32_t u = 0; u < CP_U; ++u) {
        auto* p = reinterpret_cast<cp::Word*>(tmp + u * 64);
        const bool has_prev = p[2] && cp::length(p);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t dst = base + face(6 * u, h);
            if (has_prev) {
                for (uint32_t k = 0; k < 2; ++k) {
                    noc_async_read(prev.get_noc_addr(col + k * 16) + face(u, h), dst + k * 4096, 64);
                }
            } else {
                auto* score = reinterpret_cast<cp::Word*>(dst + 4096);
                auto* value = reinterpret_cast<cp::Word*>(dst);
                for (uint32_t j = 0; j < 16; ++j) {
                    value[j] = 0;
                    score[j] = 0xce6e6b28u;
                }
            }
        }
    }
    noc_async_read_barrier();
    cp::publish(true);
    // V and S each publish the current tile and the within-slot shift.
    cp::wait(0, 4);
    cb_push_back(0, 4);
    cb_wait_front(2, 1);
    cp::scatter<1>(get_read_ptr(2), col, get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5));
    noc_async_write_barrier();
    cp::signal(get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3), 0);
}
