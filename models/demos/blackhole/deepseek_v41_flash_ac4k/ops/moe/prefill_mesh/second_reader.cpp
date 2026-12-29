// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t width = m == 1 ? 4 : 1, lanes = m == 1 ? 40 : 8;
    constexpr uint32_t x = 11, w = 12;
    constexpr auto xs = TensorAccessorArgs<1>();
    constexpr auto ws = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    const auto act = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), 2048u);
    const auto weights = TensorAccessor(ws, get_common_arg_val<uint32_t>(1), 1088u);
#ifdef TP8_STRIPES
    constexpr auto rest_spec = TensorAccessorArgs<ws.next_compile_time_args_offset()>();
    const auto rest = TensorAccessor(rest_spec, get_common_arg_val<uint32_t>(2), 1088u);
    const uint32_t tmp_rank = get_write_ptr(w);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(3)), tmp_rank, 64);
#endif
    const uint32_t lane = get_arg_val<uint32_t>(0);
    cb_reserve_back(x, m * 72);
    const uint32_t base = get_write_ptr(x);
    for (uint32_t t = 0; t < m * 72; t += 8) {
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t tile = t + ((i + lane) & 7);
            noc_async_read(act.get_noc_addr(tile), base + 2048 * tile, 2048);
        }
    }
    noc_async_read_barrier();
#ifdef TP8_STRIPES
    const uint32_t local = 9 * *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp_rank);
#endif
    cb_push_back(x, m * 72);
    for (uint32_t col = lane * width; col < 160; col += lanes * width) {
        for (uint32_t k = 0; k < 72; k += 8) {
            cb_reserve_back(w, width * 8);
            const uint32_t dst = get_write_ptr(w);
            for (uint32_t t = 0; t < width * 8; ++t) {
#ifdef TP8_STRIPES
                const uint32_t row = k + t / width;
                const bool own = row >= local && row < local + 9;
                const uint32_t src = own ? row - local : row - (row > local ? 9 : 0);
                const uint32_t id = src * 160 + col + t % width;
                noc_async_read(own ? weights.get_noc_addr(id) : rest.get_noc_addr(id), dst + 1088 * t, 1088);
#else
                const uint32_t id = (k + t / width) * 160 + col + t % width;
                noc_async_read(weights.get_noc_addr(id), dst + 1088 * t, 1088);
#endif
            }
            noc_async_read_barrier();
            cb_push_back(w, width * 8);
        }
    }
}
