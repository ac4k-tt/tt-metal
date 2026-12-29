// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), x = 4, weights = 5, result = 6, tmp = 7;
    constexpr uint32_t block = 8, lanes = 6, bytes = 2048;
    constexpr auto xs = TensorAccessorArgs<1>();
    constexpr auto ws = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto ys = TensorAccessorArgs<ws.next_compile_time_args_offset()>();
    const uint32_t col = get_arg_val<uint32_t>(0), from = get_arg_val<uint32_t>(1), lane = get_arg_val<uint32_t>(2);
    const uint32_t returned = get_semaphore(4), arrived = get_semaphore(5);
    using Address = volatile tt_l1_ptr uint32_t*;
    if (lane == lanes) {
        const auto a = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), bytes);
        const uint32_t y0 = get_arg_val<uint32_t>(3), y1 = get_arg_val<uint32_t>(4);
        const uint32_t base = get_write_ptr(tmp), ticket = base + 2 * block * bytes;
        auto dst = [&](uint32_t p) { return get_noc_multicast_addr(col, y0, col, y1, p); };
        uint32_t seq = 0;
        for (uint32_t offset = 0; offset < m; offset += 3) {
            const uint32_t rows = m - offset < 3 ? m - offset : 3;
            for (uint32_t k = 0; k < 160; k += 8) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t addr = base + (seq % 2) * block * bytes;
                    for (uint32_t i = 0; i < block; ++i) {
                        noc_async_read<bytes>(a.get_noc_addr((offset + r) * 160 + k + i), addr + i * bytes, bytes);
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait_min(reinterpret_cast<Address>(returned), (seq + 1) * lanes);
                    *reinterpret_cast<Address>(ticket) = seq + 1;
                    noc_async_write_multicast(
                        addr, dst(get_write_ptr(x) + (seq % 6) * block * bytes), block * bytes, lanes, true);
                    noc_semaphore_set_multicast(ticket, dst(arrived), lanes);
                    noc_async_writes_flushed();
                    ++seq;
                }
            }
        }
        noc_async_write_barrier();
        return;
    }
    const auto b = TensorAccessor(ws, get_common_arg_val<uint32_t>(1), 1088u);
    const auto out = TensorAccessor(ys, get_common_arg_val<uint32_t>(2), bytes);
    const uint32_t c = get_arg_val<uint32_t>(3);
    const uint64_t signal = get_noc_addr(col, from, returned);
#ifdef TP8_STRIPES
    constexpr auto rem = TensorAccessorArgs<ys.next_compile_time_args_offset()>();
    const auto rest = TensorAccessor(rem, get_common_arg_val<uint32_t>(3), 1088u);
    const uint32_t temp = get_write_ptr(weights);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(4)), temp, 64);
    noc_async_read_barrier();
    const uint32_t start = 9 * *reinterpret_cast<Address>(temp);
    const bool local = c >= start && c < start + 9;
#endif
    uint32_t seq = 0;
    for (uint32_t offset = 0; offset < m; offset += 3) {
        const uint32_t rows = m - offset < 3 ? m - offset : 3;
        for (uint32_t k = 0; k < 160; k += 8) {
            cb_reserve_back(weights, 16);
            const uint32_t p = get_write_ptr(weights);
            for (uint32_t i = 0; i < 8; ++i) {
                for (uint32_t part = 0; part < 2; ++part) {
#ifdef TP8_STRIPES
                    const uint32_t index = local ? (k + i) * 18 + part * 9 + c - start
                                                 : (k + i) * 126 + part * 63 + c - (c >= start + 9 ? 9 : 0);
                    const uint64_t addr = local ? b.get_noc_addr(index) : rest.get_noc_addr(index);
#else
                    const uint64_t addr = b.get_noc_addr((k + i) * 144 + part * 72 + c);
#endif
                    noc_async_read<1088>(addr, p + (i * 2 + part) * 1088, 1088);
                }
            }
            noc_async_read_barrier();
            cb_push_back(weights, 16);
            for (uint32_t r = 0; r < rows; ++r) {
                cb_reserve_back(x, block);
                noc_semaphore_inc(signal, 1);
                noc_semaphore_wait_min(reinterpret_cast<Address>(arrived), ++seq);
                cb_push_back(x, block);
            }
        }
    }
    cb_wait_front(result, m);
    for (uint32_t r = 0; r < m; ++r) {
        noc_async_write<bytes>(get_read_ptr(result) + r * bytes, out.get_noc_addr(r * 72 + c), bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(result, m);
    noc_async_atomic_barrier();
}
