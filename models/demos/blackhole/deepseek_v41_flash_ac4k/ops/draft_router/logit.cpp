// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto b = TensorAccessor(TensorAccessorArgs<0>(), get_common_arg_val<uint32_t>(0), 4096);
    Noc noc;
    experimental::CB zero(15);
    cb_reserve_back(14, 1);
    zero.reserve_back(1);
    cb_reserve_back(16, 1);
    const uint32_t dest = get_write_ptr(16);
    noc_async_read_one_packet(b.get_noc_addr(col), dest, 4096);
    noc.async_write_zeros(zero, 4096, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    zero.push_back(1);
    noc_async_read_barrier();
    auto* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
    for (uint32_t i = 0; i < 1024; ++i) {
        v[i] = v[i & 271u];
    }
    cb_push_back(16, 1);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
    cb_push_back(14, 1);
}
