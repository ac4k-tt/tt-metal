// SPDX-License-Identifier: Apache-2.0
// Commit all three ratio-2 sources in one dispatch after acceptance.
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"

namespace {
constexpr uint32_t face(uint32_t t, uint32_t half) { return (t / 16 * 2 + half) * 1024 + t % 16 * 64; }
}  // namespace

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    const uint32_t col = get_absolute_logical_y() * 8 + get_absolute_logical_x();
    const auto ctrl = TensorAccessor(a, get_common_arg_val<uint32_t>(0), 32);
    const uint64_t cs[] = {
        TensorAccessor(b, get_common_arg_val<uint32_t>(1), 4096).get_noc_addr(col),
        TensorAccessor(c, get_common_arg_val<uint32_t>(2), 4096).get_noc_addr(col),
        TensorAccessor(d, get_common_arg_val<uint32_t>(3), 4096).get_noc_addr(col)};
    const uint64_t prev[] = {
        TensorAccessor(e, get_common_arg_val<uint32_t>(4), 4096).get_noc_addr(col),
        TensorAccessor(f, get_common_arg_val<uint32_t>(5), 4096).get_noc_addr(col),
        TensorAccessor(g, get_common_arg_val<uint32_t>(6), 4096).get_noc_addr(col)};
    cb_reserve_back(0, 1);
    const uint32_t base = (get_write_ptr(0) + 63) & ~63u;
#if ACCEPT_WIDTH
    static_assert(ACCEPT_WIDTH == 4 || ACCEPT_WIDTH == 6);
    constexpr auto h = TensorAccessorArgs<g.next_compile_time_args_offset()>();
    const auto packet = TensorAccessor(h, get_common_arg_val<uint32_t>(7), (ACCEPT_WIDTH + 1) * U * 4);
    // 256 B of slot metadata and one aligned packet precede the 3*U vectors.
    noc_async_read(packet.get_noc_addr(0), base + 256, (ACCEPT_WIDTH + 1) * U * 4);
    const auto* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 256) + ACCEPT_WIDTH * U;
#endif
    for (uint32_t u = 0; u < U; ++u) {
#if ACCEPT_WIDTH
        // Only the writer of slot u touches word 4, even across concurrent columns.
        noc_async_read(ctrl.get_noc_addr(u), base + u * 64, 16);
        noc_async_read(ctrl.get_noc_addr(u) + 20, base + u * 64 + 20, 4);
#else
        noc_async_read(ctrl.get_noc_addr(u), base + u * 64, 32);
#endif
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t mask = 0;
    for (uint32_t u = 0; u < U; ++u) {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + u * 64);
        const uint32_t n = p[1];
#if ACCEPT_WIDTH
        const uint32_t m = counts[u];
        if (n != ACCEPT_WIDTH)
            continue;
#else
        const uint32_t m = p[4];
#endif
        const uint32_t live = p[5] ? p[5] : n;
        if (!p[0] || (n != 4 && n != 6) || live > n || m >= live)
            continue;
#if ACCEPT_WIDTH
        if (col == u) {
            p[4] = m;
            noc_async_write(base + u * 64 + 16, ctrl.get_noc_addr(u) + 16, 4);
        }
#endif
        mask |= 1u << u;
        for (uint32_t layer = 0; layer < 3; ++layer) {
            const uint32_t buf = base + 384 + (layer * U + u) * 128;
            for (uint32_t h = 0; h < 2; ++h) {
                noc_async_read(cs[layer] + face(6 * u + m, h), buf + 64 * h, 64);
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t u = 0; u < U; ++u) {
        if (!(mask & (1u << u)))
            continue;
        for (uint32_t layer = 0; layer < 3; ++layer) {
            const uint32_t buf = base + 384 + (layer * U + u) * 128;
            for (uint32_t h = 0; h < 2; ++h) {
                noc_async_write(buf + 64 * h, prev[layer] + face(u, h), 64);
            }
        }
    }
    noc_async_write_barrier();
}
