// SPDX-License-Identifier: Apache-2.0
#include "flow.h"

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1);
    constexpr uint32_t w = get_compile_time_arg_val(0);
    auto dest = [&](uint32_t addr) { return cp::rect(x, y, w, CP_RATIO * 8 / w, addr); };
    constexpr uint32_t size = CP_U <= 2 ? 1024 : 2048;
    const uint32_t base = get_write_ptr(22);
    const uint32_t flag = get_semaphore(0);
    uint32_t live;
    if constexpr (CP_LOCAL) {
        cb_wait_front(18, 1);
        live = *reinterpret_cast<cp::Word*>(get_read_ptr(18));
    } else {
        live = cp::wait(0) - 1;
    }
    DeviceZoneScopedN("CP_BCAST");
    // Keep each prefix length in a separate aligned word. Both transfers
    // use the same NoC1 multicast VC and destination rectangle. Issuing
    // the next stripe never overwrites a watermark still being fetched.
    const uint32_t signals = get_write_ptr(0);
    if constexpr (CP_LOCAL && CP_RATIO == 1) {
        // Separate source word: subsequent prefix updates cannot overwrite
        // this predicate while the multicast engine is reading it.
        const uint32_t pred = signals + 2048;
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pred), live + 1);
        noc_semaphore_set_multicast(pred, dest(get_semaphore(7)), CP_RATIO * 8);
    }
    constexpr uint32_t act = CP_U <= 2 ? 21 : 22;
    for (uint32_t i = 0; i < 160;) {
        constexpr uint32_t stripe = CP_LOCAL ? 5 : 20;
        if constexpr (CP_LOCAL) {
            if (live)
                cb_wait_front(act, i + stripe);
        } else {
            if (i)
                cp::wait(i / 20);
        }
        const uint32_t src = base + i * size;
        const uint32_t sig = signals + (i / stripe) * 32;
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sig), live ? i + stripe + 1 : 1);
        if (live)
            noc_async_write_multicast<stripe * size>(src, dest(src), stripe * size, CP_RATIO * 8, true);
        noc_semaphore_set_multicast(sig, dest(flag), CP_RATIO * 8);
        i += stripe;
        if (!live)
            break;
    }
    noc_async_write_barrier();
}
