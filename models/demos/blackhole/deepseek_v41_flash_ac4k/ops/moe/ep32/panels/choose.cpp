// SPDX-License-Identifier: Apache-2.0
// Count the first part of THIS request. No hot-expert list is a model input.
#include "api/dataflow/dataflow_api.h"
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t addr) { return reinterpret_cast<Words>(addr); }
void kernel_main() {
    constexpr uint32_t workers = 64, n = 384;
    constexpr uint32_t cnt = get_compile_time_arg_val(0);
    constexpr uint32_t chunk = get_compile_time_arg_val(1) / workers;
    constexpr auto ms = TensorAccessorArgs<2>();
    constexpr auto os = TensorAccessorArgs<ms.next_compile_time_args_offset()>();
    const auto routes = TensorAccessor(ms, get_common_arg_val<uint32_t>(0), 64u);
    const auto out = TensorAccessor(os, get_common_arg_val<uint32_t>(1), 64u);
    const uint32_t lane = get_arg_val<uint32_t>(0);
    const uint32_t buf = get_write_ptr(0), hist = buf + chunk * 64, top = hist + workers * n * 4;
    for (uint32_t j = 0; j < chunk; ++j) {
        noc_async_read_page(lane * chunk + j, routes, buf + j * 64);
    }
    for (uint32_t e = 0; e < n; e++) {
        ptr(hist)[e] = 0;
    }
    noc_async_read_barrier();
    for (uint32_t j = 0; j < chunk; ++j) {
        for (uint32_t k = 0; k < 6; k++) {
            const uint32_t e = ptr(buf + j * 64)[k] & 65535;
            if (e < n) {
                ++ptr(hist)[e];
            }
        }
    }
    const uint32_t done = get_semaphore(0);
    if (lane) {
        const uint32_t x = get_common_arg_val<uint32_t>(2), y = get_common_arg_val<uint32_t>(3);
        noc_async_write<n * 4>(hist, get_noc_addr(x, y, hist + lane * n * 4), n * 4);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, done), 1);
        noc_async_atomic_barrier();
        return;
    }
    noc_semaphore_wait_min(ptr(done), workers - 1);
    for (uint32_t e = 0; e < n; ++e) {
        uint32_t v = 0;
        for (uint32_t p = 0; p < workers; ++p) {
            v += ptr(hist)[n * p + e];
        }
        ptr(hist)[e] = v + 1;
    }
    for (uint32_t j = 0; j < 16; j++) {
        uint32_t winner = 0xffffffff;
        if (j < cnt) {
            uint32_t best = 0;
            for (uint32_t e = 0; e < n; e++) {
                const uint32_t v = ptr(hist)[e];
                if (v > best) {
                    best = v;
                    winner = e;
                }
            }
            ptr(hist)[winner] = 0;
        }
        ptr(top)[j] = winner;
    }
    noc_async_write_page(0, out, top);
    noc_async_write_barrier();
}
