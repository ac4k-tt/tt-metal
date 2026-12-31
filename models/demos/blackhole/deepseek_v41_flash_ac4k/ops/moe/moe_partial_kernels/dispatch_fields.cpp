// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "dispatch_fields.h"

// Q publishes each complete, fixed-size L1 record before setting that row's bit.
void kernel_main() {
    using namespace dsv41::moe;
    constexpr auto id_args = TensorAccessorArgs<0>();
    constexpr auto score_args = TensorAccessorArgs<id_args.next_compile_time_args_offset()>();
    const auto records = get_arg_val<uint32_t>(0);
    const auto ids = TensorAccessor(id_args, get_arg_val<uint32_t>(1), field_bytes);
    const auto scores = TensorAccessor(score_args, get_arg_val<uint32_t>(2), field_bytes);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    noc_semaphore_wait(ready, (1u << rows) - 1);
    for (uint32_t row = 0; row < rows; ++row) {
        noc_async_write(records + field_offset(row, false), ids.get_noc_addr(row), field_bytes);
        noc_async_write(records + field_offset(row, true), scores.get_noc_addr(row), field_bytes);
    }
    noc_async_write_barrier();
}
