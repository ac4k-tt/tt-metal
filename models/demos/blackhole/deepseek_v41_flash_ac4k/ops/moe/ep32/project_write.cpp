// SPDX-License-Identifier: Apache-2.0
#include "project_data.hpp"

void kernel_main() {
    using namespace project;
    const auto x = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), xa);
    const auto y = TensorAccessor(ys, get_common_arg_val<uint32_t>(3), rm ? 20480u : yc);
    const uint32_t lane = get_arg_val<uint32_t>(0);
    const uint32_t col = get_arg_val<uint32_t>(1) * ct;
    cb_wait_front(meta, 1);
    const uint32_t limit = ptr(get_read_ptr(meta))[0];
    Broadcast<false> send;
    auto prefetch = [&](uint32_t row) {
        cb_reserve_back(a, k);
        if (!send.sender) {
            send.receive();
        } else {
            const uint32_t addr = get_write_ptr(a);
            for (uint32_t i = 0; i < k; i++) {
                noc_async_read<xa>(x.get_noc_addr(row * k + i), addr + i * xa, xa);
            }
            noc_async_read_barrier();
            send.publish(addr, k * xa);
        }
        cb_push_back(a, k);
    };
    // Fill the second activation slot while TRISC consumes the previous one.
    if (lane < limit) {
        prefetch(lane);
    }
    for (uint32_t r = lane; r < limit; r += lanes) {
        if (r + lanes < limit) {
            prefetch(r + lanes);
        }
        cb_wait_front(out, ct);
        const uint32_t base = get_read_ptr(out);
        if constexpr (rm) {
            constexpr uint32_t bytes = ct * 32 * 4;
            for (uint32_t j = 0; j < 32; j++) {
                noc_async_write<bytes>(base + j * bytes, y.get_noc_addr(r * 32 + j, col * 128), bytes);
            }
        } else {
            for (uint32_t j = 0; j < ct; j++) {
                noc_async_write<yc>(base + j * yc, y.get_noc_addr(r * n + col + j), yc);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(out, ct);
    }
    noc_async_full_barrier();
}
