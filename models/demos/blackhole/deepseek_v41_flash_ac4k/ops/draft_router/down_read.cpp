// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t id = get_arg_val<uint32_t>(0);
    const auto w = TensorAccessor(TensorAccessorArgs<0>(), get_common_arg_val<uint32_t>(0), 1088);
    cb_reserve_back(19, 36);
    const uint32_t dst = get_write_ptr(19);
    for (uint32_t i = 0; i < 36; ++i) {
        noc_async_read_one_packet(w.get_noc_addr(i * 40 + id), dst + i * 1088, 1088);
    }
    noc_async_read_barrier();
    cb_push_back(19, 36);
    cb_reserve_back(2, 9);
    for (uint32_t k = 0; k < 9; ++k) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(k + 1)), 1);
        cb_push_back(2, 1);
    }
}
