// SPDX-License-Identifier: Apache-2.0
// One complete four-stream tile per eight Draft inputs. All physical
// groups are live. Readout pulls its own copy in parallel with this worker.
#include "quads.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), groups = (rows + 7) / 8;
    static_assert(rows == 12 || rows == 24);
    constexpr auto xa = TensorAccessorArgs<1>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), 4096);
    const auto w = TensorAccessor(wa, get_common_arg_val<uint32_t>(1), 4096);
    const uint32_t r = get_arg_val<uint32_t>(0);
    cb_reserve_back(18, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18)) = (1u << rows) - 1;
    cb_push_back(18, 1);
    cb_reserve_back(10, 4 * groups);
    const uint32_t dst = get_write_ptr(10);
    Noc noc;
    experimental::CB buffer(10);
    for (uint32_t g = 0; g < groups; ++g) {
        const bool half = (g * 8 + 4 == rows);
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t address = (g * 4 + j) * 4096;
            if (half) {
                noc.async_write_zeros(buffer, 2048, {.offset_bytes = address + 2048});
            }
            noc_async_read_one_packet(x.get_noc_addr(g * 160 + r * 4 + j), dst + address, half ? 2048 : 4096);
        }
    }
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    cb_push_back(10, 4 * groups);
    load_full_columns<0>(w, r, get_write_ptr(11));
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
}
