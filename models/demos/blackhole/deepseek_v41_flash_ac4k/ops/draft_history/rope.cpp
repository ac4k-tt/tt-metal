// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), width = get_compile_time_arg_val(1);
    constexpr uint32_t page = get_compile_time_arg_val(2);
    static_assert(page <= 128);
    constexpr auto xa = TensorAccessorArgs<3>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const uint32_t layer = get_arg_val<uint32_t>(0), row = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(layer), 2048);
    const auto p = TensorAccessor(pa, get_common_arg_val<uint32_t>(3), page);
    const auto cos = TensorAccessor(ca, get_common_arg_val<uint32_t>(4), 128);
    const auto sin = TensorAccessor(ca, get_common_arg_val<uint32_t>(5), 128);
    const auto idx = TensorAccessor(ia, get_common_arg_val<uint32_t>(6 + row % width), 4 * rows);

    const uint32_t tmp = get_write_ptr(3);
    const auto* control = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tmp);
#ifdef DRAFT_CONTROL
    static_assert(page == 8 || page == 128);
    constexpr uint32_t column = 1;
    noc_async_read(p.get_noc_addr(row), tmp, page);
#else
    const uint32_t column = row % (page / 4);
    noc_async_read(p.get_noc_addr(row / (page / 4)), tmp, page);
#endif
    noc_async_read(idx.get_noc_addr(0), tmp + 128, rows * 4);
    Noc noc;
    experimental::CB rot(1);
    rot.reserve_back(2);
    noc.async_write_zeros(rot, 4096, {.offset_bytes = 0});
    cb_reserve_back(0, 2);
    noc_async_read_barrier();
    const uint32_t position = control[32 + row] == 0xffffffffu ? 0 : control[column];
    noc_async_read(cos.get_noc_addr(position), tmp + 256, 128);
    noc_async_read(sin.get_noc_addr(position), tmp + 384, 128);
    for (uint32_t j = 0; j < 2; ++j) {
        noc_async_read(x.get_noc_addr(14 + j), get_write_ptr(0) + 2048 * j, 2048);
    }
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    cb_push_back(0, 2);
    auto* matrix = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot.get_write_ptr());
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t c = control[64 + i] & 0xffff;
        const uint32_t s = control[96 + i] & 0xffff;
        const uint32_t dest = (i / 16) * 512 + ((i / 8) % 2) * 384 + (i % 8) * 17;
        matrix[dest] = c | (s << 16);
        matrix[dest + 8] = (s ^ 0x8000u) | (c << 16);
    }
    rot.push_back(2);
}
