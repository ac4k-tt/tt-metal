// SPDX-License-Identifier: Apache-2.0
#include "flow.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t size = CP_RATIO * 2048;
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(0), size);
    const uint32_t col = get_arg_val<uint32_t>(0);
    constexpr uint32_t act = CP_U <= 2 ? 21 : 22;
    cb_reserve_back(18, 1);
    const uint32_t live = cp::wait(0) - 1;
    *reinterpret_cast<cp::Word*>(get_write_ptr(18)) = live;
    cb_push_back(18, 1);
    if constexpr (CP_FULL) {
        if (!live)
            return;
    }
    if (live) {
        cb_reserve_back(act, 160);
        constexpr uint32_t block = CP_LOCAL ? 5 : 20;
        for (uint32_t stripe = 0; stripe < 160 / block; ++stripe) {
            if (stripe)
                cp::wait(0, (stripe + 1) * block + 1);
            cb_push_back(act, block);
        }
    } else {
        Noc noc;
        experimental::CB zeros(16);
        zeros.reserve_back(1);
        noc.async_write_zeros(zeros, size);
        noc.write_zeros_l1_barrier();
        zeros.push_back(1);
    }
    cb_wait_front(16, 1);
    DeviceZoneScopedN("CP_CANDIDATE");
    const uint32_t src = get_read_ptr(16);
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);
    if constexpr (CP_FULL && CP_RATIO == 2) {
#if CP_FOLD
        cp::rows<0>(src, col, get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2));
#else
        const uint64_t peer = get_noc_addr(x, y, get_write_ptr(0) + col / 16 * 4096);
        noc_async_write_one_packet(src, peer + 8192, size);
#endif
    }
    if constexpr (CP_FULL && CP_RATIO == 1) {
        constexpr uint32_t first = 1;
        cp::scatter<0>(src, col, get_common_arg_val<uint32_t>(first), get_common_arg_val<uint32_t>(first + 1));
    } else {
        noc_async_write(src, out.get_noc_addr(col), size);
    }
    noc_async_write_barrier();
    if constexpr (CP_FULL)
        cp::signal(x, y, 0);
}
