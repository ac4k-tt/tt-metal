// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Copy a different contiguous suffix on each rank. Each core owns a
// separate interval of pages. Rows in tiled inputs are 128-aligned.
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t words = get_compile_time_arg_val(1);
    constexpr uint32_t planes = get_compile_time_arg_val(2);
    constexpr uint32_t full = get_compile_time_arg_val(3);
    constexpr uint32_t width = get_compile_time_arg_val(4);
    constexpr uint32_t bytes = get_compile_time_arg_val(5);
    constexpr uint32_t back = get_compile_time_arg_val(6);
    constexpr uint32_t stripe = width / 128 * words;
    constexpr uint32_t length = full / 128 * words;
    constexpr uint32_t span = planes * stripe;
    constexpr uint32_t batch = 32768 / bytes;
    static_assert(batch && bytes % 64 == 0);
    constexpr auto a = TensorAccessorArgs<7>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(a, get_common_arg_val<uint32_t>(0), bytes);
    const auto target = TensorAccessor(b, get_common_arg_val<uint32_t>(1), bytes);
    const auto start = TensorAccessor(c, get_common_arg_val<uint32_t>(2), 256u);
    const uint32_t lane = get_arg_val<uint32_t>(0) + SIDE * cores;
    const uint32_t base = get_write_ptr(SIDE);
    const uint32_t lo = lane * span / (2 * cores);
    const uint32_t hi = (lane + 1) * span / (2 * cores);
    if (lo >= hi) {
        return;
    }
    noc_async_read_page(0, start, base);
    noc_async_read_barrier();
    const uint32_t index = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base)[width / 128];
    const uint32_t skip = (index / 128) * words;
    auto mapped = [&](uint32_t i) { return (i / stripe) * length + skip + i % stripe; };
    for (uint32_t j = lo; j < hi; j += batch) {
        const uint32_t size = j + batch > hi ? hi - j : batch;
        for (uint32_t p = 0; p < size; ++p) {
            const uint32_t id = back ? j + p : mapped(j + p);
            noc_async_read<bytes>(source.get_noc_addr(id), base + p * bytes, bytes);
        }
        noc_async_read_barrier();
        for (uint32_t p = 0; p < size; ++p) {
            const uint32_t id = back ? mapped(j + p) : j + p;
            noc_async_write<bytes>(base + p * bytes, target.get_noc_addr(id), bytes);
        }
        noc_async_write_barrier();
    }
}
