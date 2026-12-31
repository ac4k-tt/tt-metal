// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto ys = TensorAccessorArgs<1>();
    constexpr auto cs = TensorAccessorArgs<ys.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(ys, get_common_arg_val<uint32_t>(0), 1088u);
    const auto counts = TensorAccessor(cs, get_common_arg_val<uint32_t>(1), 1536u);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    cb_reserve_back(1, 1);
    const uint32_t buf = get_write_ptr(1);
    noc_async_read(counts.get_noc_addr(0), buf, 1536);
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    uint32_t segments = 0;
    for (uint32_t i = 0; i < 384; ++i) {
        segments += (words[i] + 31) / 32 * 5;
    }
    words[0] = (segments + 119 - worker) / 120;
    cb_push_back(1, 1);
    for (uint32_t segment = worker; segment < segments; segment += 120) {
        cb_reserve_back(0, 32);
        const uint32_t dest = get_write_ptr(0);
        // Consecutive tiles of one segment live in one L1 or one DRAM bank.
        const uint32_t start = get_common_arg_val<uint32_t>(2), slots = get_common_arg_val<uint32_t>(3);
        const auto src = segment < slots * 120 ? get_noc_addr(start + segment / 120 * 32 * 1088)
                                               : y.get_noc_addr(segment / 8 * 256 + segment % 8);
        noc_async_read(src, dest, 32 * 1088);
        noc_async_read_barrier();
        cb_push_back(0, 32);
    }
}
