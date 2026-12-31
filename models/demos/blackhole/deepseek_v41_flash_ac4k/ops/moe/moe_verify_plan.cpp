// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "moe_verify_rows.h"

void kernel_main() {
    const auto ctrl = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(0), 32);
    const uint32_t scratch = get_write_ptr(0);
    noc_async_read(ctrl.get_noc_addr(0), scratch, 32);
    noc_async_read_barrier();
    auto* windows = reinterpret_cast<volatile tt_l1_ptr moe_verify::Window*>(get_common_arg_val<uint32_t>(1));
    moe_verify::plan<get_compile_time_arg_val(0)>(
        windows, reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch), get_common_arg_val<uint32_t>(2));
}
