// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "valid.h"

void kernel_main() {
    DeviceZoneScopedN("QR_ALL");
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t capacity = get_compile_time_arg_val(1);
    constexpr uint32_t sem_id = get_compile_time_arg_val(2);
    constexpr auto ca = TensorAccessorArgs<3>();
    constexpr auto ha = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto constants = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 4096);
    const auto ctrl = TensorAccessor(ha, get_common_arg_val<uint32_t>(1), width);
    const uint32_t first = get_arg_val<uint32_t>(0);

    cb_reserve_back(18, 1);
    const uint32_t addr = get_write_ptr(18);
    const uint32_t live = (read_valid_rows<width, capacity>(ctrl, addr) >> first) & 15u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = live;
    cb_push_back(18, 1);

    cb_reserve_back(1, 5);
    cb_reserve_back(0, 5);
    const uint32_t dst = get_write_ptr(0);
    // Affine weights and biases cover two faces. The gate tiles are used
    // after transpose, in the first eight rows of the first face only.
    for (uint32_t p = 0; p < 4; ++p) {
        noc_async_read(constants.get_noc_addr(p), dst + p * 4096, p < 2 ? 2048 : 512);
    }
    noc_async_read(constants.get_noc_addr(4), dst + 4 * 4096, 4096);

    // Each page contains eight partial projections. Select local token t
    // into row 2*t for the subsequent transpose into SFPU lanes.
    Noc noc;
    experimental::CB select(2);
    select.reserve_back(1);
    noc.async_write_zeros(select, 4096, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    auto* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(select.get_write_ptr());
    for (uint32_t p = 0; p < 8; ++p) {
        for (uint32_t t = 0; t < 4; ++t) {
            a[(p / 4) * 256 + 2 * t * 16 + (p % 4) * 4 + t] = 0x3f800000u;
        }
    }
    select.push_back(1);
    noc_async_read_barrier();
    cb_push_back(0, 5);

    // All five pages are sent even for an idle group. Always drain the
    // matching arrival count before reusing the same addresses.
    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    noc_semaphore_wait(sem, 40);
    noc_semaphore_set(sem, 0);
    cb_push_back(1, 5);
    {
        DeviceZoneScopedN("QR_gotQ");
    }
}
