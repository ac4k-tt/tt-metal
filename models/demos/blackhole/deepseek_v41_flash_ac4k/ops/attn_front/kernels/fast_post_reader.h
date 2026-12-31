// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "valid.h"

inline void fast_post_reader(uint32_t first) {
    DeviceZoneScopedN("QR_ALL");
    [[maybe_unused]] constexpr uint32_t width = get_compile_time_arg_val(AF_S_CT + 0);
    [[maybe_unused]] constexpr uint32_t capacity = get_compile_time_arg_val(AF_S_CT + 1);
    constexpr uint32_t sem_id = get_compile_time_arg_val(AF_S_CT + 2);
    constexpr auto ca = TensorAccessorArgs<AF_S_CT + 3>();
    constexpr auto ha = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto constants = TensorAccessor(ca, get_common_arg_val<uint32_t>(AF_S_ARGS + 0), 512);
    [[maybe_unused]] const auto ctrl = TensorAccessor(ha, get_common_arg_val<uint32_t>(AF_S_ARGS + 1), width);

    cb_reserve_back(18, 1);
    const uint32_t addr = get_write_ptr(18);
    const uint32_t live = (read_valid_rows<width, capacity>(ctrl, addr) >> first);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = live;
    cb_push_back(18, 1);
    const uint32_t active = AF_SKIP_IDLE ? post_active_groups(live, AF_POST_GROUPS) : AF_POST_GROUPS;
    if (!active) {
        return;
    }

    cb_reserve_back(1, 4 * AF_POST_GROUPS);
    cb_reserve_back(0, 5);
    const uint32_t dst = get_write_ptr(0);
    Noc noc;
    experimental::CB params(0);
    noc.async_write_zeros(params, 5 * 4096);
    noc.write_zeros_l1_barrier();
    for (uint32_t p = 0; p < 4; ++p) {
        noc_async_read_one_packet(constants.get_noc_addr(p), dst + (p / 2) * 4096 + (p % 2) * 1024, 512);
    }
    for (uint32_t p = 0; p < 2; ++p) {
        noc_async_read_one_packet(constants.get_noc_addr(4 + p), dst + (2 + p) * 4096, 512);
        noc_async_read_one_packet(constants.get_noc_addr(6) + p * 64, dst + 4 * 4096 + 2560 + p * 1024, 64);
    }

    // Each page contains eight partial projections. Select local token t
    // into row 2*t for the subsequent transpose into SFPU lanes.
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

    // Each active group has one stripe from all 32 readout workers.
    // Leave the fixed CB offsets intact even when skipping a group.
    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    noc_semaphore_wait(sem, 32 * active);
    noc_semaphore_set(sem, 0);
    cb_push_back(1, 4 * AF_POST_GROUPS);
    {
        DeviceZoneScopedN("AF_POST_INPUT");
    }
}
