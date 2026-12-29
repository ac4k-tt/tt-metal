// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

// Synchronization only. Producers write disjoint interleaved L1 tiles or
// rows. Each notification follows a completed write barrier. No row ever
// overwrites data that a different row of the RMS operation could need.
void kernel_main() {
    auto notify = [&](uint32_t id, uint32_t arg, uint32_t w, uint32_t h, uint32_t value = 1) {
        const uint32_t flag = get_semaphore(id);
        noc_semaphore_set(cp::sem(id), value);
        const uint32_t x = get_common_arg_val<uint32_t>(arg + 1), y = get_common_arg_val<uint32_t>(arg + 2);
        noc_semaphore_set_multicast(flag, cp::rect(x, y, w, h, flag), w * h);
    };
    // Resolve row ownership while the projection is loading. The high
    // sentinel distinguishes the all-idle mask from an unissued word.
    constexpr auto ca = TensorAccessorArgs<0>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 32);
    const uint32_t tmp = get_write_ptr(0);
    for (uint32_t u = 0; u < CP_U; ++u) noc_async_read(ctrl.get_noc_addr(u), tmp + u * 64, 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t mask = cp::issued, rows = 0;
    for (uint32_t u = 0; u < CP_U; ++u) {
        const uint32_t count = cp::length(reinterpret_cast<cp::Word*>(tmp + u * 64));
        mask |= ((1u << count) - 1) << (6 * u);
        rows += count;
    }
    notify(7, 0, 6, CP_U, mask);
    // WiK shares NoC0 with the GDDR readers. Start its L1 prefetch
    // on the first x fragment, while other columns and RMSNorm finish.
    // An idle group produces no x and must still release the index cores.
    if (rows)
        cp::wait(0);
    notify(7, 2, 4, 1, mask);
    if (!rows) {
        noc_async_write_barrier();
        return;
    }
#if CP_FOLD
    cp::wait(0, 2 * 32);
#else
    cp::wait(0, 2 * 16);
#endif
    {
        DeviceZoneScopedN("CP_X_READY");
    }
    notify(1, 0, 6, CP_U);
    cp::wait(2, 2 * rows);
    {
        DeviceZoneScopedN("CP_Z_READY");
    }
    notify(3, 2, 4, 1);
    cp::wait(4, 2 * 4);
    {
        DeviceZoneScopedN("CP_K_READY");
    }
    notify(5, 0, 6, CP_U);
    noc_async_write_barrier();
}
