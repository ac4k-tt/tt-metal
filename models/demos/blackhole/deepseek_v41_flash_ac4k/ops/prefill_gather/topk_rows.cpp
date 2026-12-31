// SPDX-License-Identifier: Apache-2.0
// Keep query rows that used two top-k workers on the same two-worker
// path. Padding touches neither the key dimension nor the actual scores.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    constexpr uint32_t full = get_compile_time_arg_val(2);
    constexpr uint32_t height = get_compile_time_arg_val(3);
    constexpr uint32_t size = get_compile_time_arg_val(4);
    constexpr uint32_t restore = get_compile_time_arg_val(5);
    constexpr uint32_t alignment = size & (0u - size);
    constexpr uint32_t step = alignment < 8192 ? alignment : 8192;
    static_assert(size % step == 0 && step % 64 == 0);
    constexpr uint32_t blocks = size / step;
    constexpr auto xs = TensorAccessorArgs<6>();
    constexpr auto ys = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto ps = TensorAccessorArgs<ys.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), size);
    const auto y = TensorAccessor(ys, get_common_arg_val<uint32_t>(1), size);
    const auto positions = TensorAccessor(ps, get_common_arg_val<uint32_t>(2), 256u);
    const uint32_t base = get_write_ptr(SIDE);
    const uint32_t zeros = base + 8 * step;
    noc_async_read_page(0, positions, base);
    if constexpr (!restore) {
        for (uint32_t offset = 0; offset < step; offset += MEM_ZEROS_SIZE) {
            const uint32_t left = step - offset;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zeros + offset, left > MEM_ZEROS_SIZE ? MEM_ZEROS_SIZE : left);
        }
    }
    noc_async_read_barrier();
    const uint32_t start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base)[width / 128];
    const uint32_t shift = start + width == full ? height - width : 0;
    const uint32_t lane = get_arg_val<uint32_t>(0) + SIDE * cores;
    constexpr uint32_t pages = (restore ? width : height) * blocks;
    const uint32_t lo = pages * lane / (cores * 2), hi = pages * (lane + 1) / (cores * 2);
    for (uint32_t i = lo; i < hi; i += 8) {
        const uint32_t count = hi - i < 8 ? hi - i : 8;
        for (uint32_t k = 0; k < count; k++) {
            const uint32_t target = (i + k) / blocks;
            const uint32_t source = restore ? target + shift : target - shift;
            if (restore || source < width) {
                noc_async_read<step>(x.get_noc_addr(source, (i + k) % blocks * step), base + k * step, step);
            }
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < count; k++) {
            const uint32_t target = (i + k) / blocks;
            const uint32_t at = restore || target - shift < width ? base + k * step : zeros;
            noc_async_write<step>(at, y.get_noc_addr(target, (i + k) % blocks * step), step);
        }
        noc_async_write_barrier();
    }
}
