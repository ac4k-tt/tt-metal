// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t word = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(a, get_common_arg_val<uint32_t>(0), 12u);
    const auto scores = TensorAccessor(b, get_common_arg_val<uint32_t>(1), 12u);
    const auto lengths = TensorAccessor(c, get_common_arg_val<uint32_t>(2), 64u);
    const auto out = TensorAccessor(d, get_common_arg_val<uint32_t>(3), 64u);
    const uint32_t buf = get_write_ptr(0);
    noc_async_read_page(0, lengths, buf);
    noc_async_read_barrier();
    const uint32_t n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf)[word];
    const auto* idx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf + 64);
    const auto* w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf + 128);
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 192);
    for (uint32_t j = 0; j < 16; j++) {
        record[j] = 0;
    }
    for (uint32_t t = get_arg_val<uint32_t>(0); t < rows; t += workers) {
        noc_async_read_page(t, ids, buf + 64);
        noc_async_read_page(t, scores, buf + 128);
        noc_async_read_barrier();
        for (uint32_t j = 0; j < 6; j++) {
            record[j] = t < n ? uint32_t(idx[j]) | (uint32_t(w[j]) << 16) : 0xffff;
        }
        noc_async_write_page(t, out, buf + 192);
        noc_async_write_barrier();
    }
}
