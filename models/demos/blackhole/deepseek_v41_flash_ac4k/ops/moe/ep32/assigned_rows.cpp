// SPDX-License-Identifier: Apache-2.0
#include "activation_tiles.hpp"
void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr auto xs = TensorAccessorArgs<1>();
    constexpr auto ns = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto ps = TensorAccessorArgs<ns.next_compile_time_args_offset()>();
    constexpr auto ys = TensorAccessorArgs<ps.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), 5504u);
    const auto count = TensorAccessor(ns, get_common_arg_val<uint32_t>(1), 64u);
    const auto ids = TensorAccessor(ps, get_common_arg_val<uint32_t>(2), 128u);
    const auto y = TensorAccessor(ys, get_common_arg_val<uint32_t>(3), 1088u);
    const uint32_t info = get_write_ptr(SIDE), rows = info + 192, tiled = rows + 32 * 1088;
    noc_async_read_page(0, count, info);
    noc_async_read_barrier();
    const uint32_t limit = 5 * (*reinterpret_cast<Word>(info));
    for (uint32_t j = get_arg_val<uint32_t>(0) + SIDE * cores; j < limit; j += 2 * cores) {
        noc_async_read_page(j / 5, ids, info + 64);
        noc_async_read_barrier();
        const auto* indices = reinterpret_cast<Word>(info + 64);
        for (uint32_t r = 0; r < 32; r++) {
            noc_async_read<1088>(src.get_noc_addr(indices[r], 64 + (j % 5) * 1088), rows + r * 1088, 1088);
        }
        noc_async_read_barrier();
        transpose_bytes<true>(tiled, rows);
        for (uint32_t t = 0; t < 32; t++) {
            noc_async_write<1088>(tiled + t * 1088, y.get_noc_addr(j * 32 + t), 1088);
        }
        noc_async_write_barrier();
    }
}
