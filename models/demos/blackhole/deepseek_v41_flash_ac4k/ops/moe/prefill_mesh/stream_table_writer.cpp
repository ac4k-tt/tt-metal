// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    const auto spill = TensorAccessor(TensorAccessorArgs<1>(), get_common_arg_val<uint32_t>(0), 1088u);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    cb_wait_front(1, 1);
    const uint32_t turns = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(1));
    for (uint32_t t = 0; t < turns; ++t) {
        if (t < n) {
            cb_wait_front(17, 32);
            cb_pop_front(17, 32);
        } else {
            cb_wait_front(18, 32);
            const uint32_t src = get_read_ptr(18), start = ((t - n) * 120 + worker) * 32;
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_write(src + r * 1088, spill.get_noc_addr(start + r), 1088);
            }
            noc_async_writes_flushed();
            cb_pop_front(18, 32);
        }
    }
    noc_async_write_barrier();
}
