// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "sample_copy.hpp"

void kernel_main() {
    constexpr uint32_t slots = get_compile_time_arg_val(0), n = get_compile_time_arg_val(1);
    constexpr auto ca = TensorAccessorArgs<2>();
    constexpr auto va = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<va.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const auto hidden = TensorAccessor(ha, get_common_arg_val<uint32_t>(3), 2048);
    const uint32_t worker = sample_rows::worker();
    if constexpr (n == 4) {
        const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 128);
        const auto input = TensorAccessor(va, get_common_arg_val<uint32_t>(1), 4096);
        const auto output = TensorAccessor(la, get_common_arg_val<uint32_t>(2), 4096);
        CircularBuffer scores(3);
        scores.reserve_back(6);
        const uint32_t base = scores.get_write_ptr();
        const uint32_t control = base + 5 * 4096;
        noc_async_read(ctrl.get_noc_addr(1), control, 128);
        Noc noc;
        noc.async_write_zeros(scores, 5 * 4096, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control)[2];
        for (uint32_t col = worker, dst = base; col < sample_rows::vocab_columns;
             col += sample_rows::workers, dst += 4096) {
            sample_rows::gather<slots, n>(input.get_noc_addr(col), dst, mask);
        }
        noc_async_read_barrier();
        for (uint32_t col = worker, src = base; col < sample_rows::vocab_columns;
             col += sample_rows::workers, src += 4096) {
            noc_async_write_one_packet(src, output.get_noc_addr(col), 4096);
        }
    }
    cb_wait_front(1, sample_rows::tiles);
    const auto start = get_read_ptr(1);
    for (uint32_t i = 0; i < sample_rows::tiles; ++i) {
        noc_async_write_one_packet(start + i * 2048, hidden.get_noc_addr(worker + i * sample_rows::workers), 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(1, sample_rows::tiles);
}
