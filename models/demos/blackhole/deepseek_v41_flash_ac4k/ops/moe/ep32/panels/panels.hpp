// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../sparse/return.hpp"
namespace route_back {
constexpr uint32_t page_bytes = 8 * tile;

template <typename T>
inline uint64_t tile_at(const T& tensor, uint32_t i) {
    return tensor.get_noc_addr(i / 8, (i % 8) * tile);
}
constexpr auto as = TensorAccessorArgs<2>();
constexpr auto bs = TensorAccessorArgs<as.next_compile_time_args_offset()>();
constexpr auto cs = TensorAccessorArgs<bs.next_compile_time_args_offset()>();
constexpr auto zs = TensorAccessorArgs<cs.next_compile_time_args_offset()>();
inline void obtain(uint32_t local, uint32_t destination, uint32_t unit, uint32_t where) {
    const auto gu = TensorAccessor(as, get_common_arg_val<uint32_t>(ports + workers), page_bytes);
    const auto down = TensorAccessor(bs, get_common_arg_val<uint32_t>(ports + workers + 1), page_bytes);
    const bool gate = unit < 48;
    const uint32_t base =
        gate ? local * 23040 + destination * 720 + unit * part : local * 11520 + destination * 360 + (unit - 48) * part;
    for (uint32_t k = 0; k < part; ++k) {
        const auto src = gate ? tile_at(gu, base + k) : tile_at(down, base + k);
        noc_async_read<tile>(src, where + k * tile, tile);
    }
}
inline Words list() {
    const auto data = TensorAccessor(cs, get_common_arg_val<uint32_t>(ports + workers + 2), 64u);
    const uint32_t b = get_write_ptr(scratch);
    noc_async_read_page(0, data, b);
    noc_async_read_barrier();
    return ptr(b);
}
}  // namespace route_back
