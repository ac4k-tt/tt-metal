// SPDX-License-Identifier: Apache-2.0
// One worker per ordered Top-6 position. Each live row contributes exactly
// one completed 10 KiB L1 write, irrespective of which EP group supplied it.
#include "api/dataflow/dataflow_api.h"
#include "../moe_verify_rows.h"

void kernel_main() {
    if (!moe_verify::window().count) return;
    constexpr auto windows = get_compile_time_arg_val(0);
    constexpr auto consumers = get_compile_time_arg_val(1);
    const uint32_t position = get_arg_val<uint32_t>(0);
    const uint32_t word = get_common_arg_val<uint32_t>(0);
    auto* arrivals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word);
    uint32_t expected = moe_verify::window().count;
    if constexpr (windows == 2) expected += (&moe_verify::window())[1].count;

    noc_semaphore_wait(arrivals, expected);
    noc_semaphore_set(arrivals, 0);
    auto publish = [&](uint32_t i, uint32_t amount) {
        const uint32_t xy = get_common_arg_val<uint32_t>(1 + i);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, word), amount);
    };
    // The six positions can complete in any order. Distribute the bit to
    // every stripe. Independently release the four return endpoints.
    for (uint32_t i = 0; i < consumers; ++i) publish(i, 1u << position);
    for (uint32_t i = 0; i < 4; ++i) publish(consumers + i, 1);
    noc_async_atomic_barrier();
}
