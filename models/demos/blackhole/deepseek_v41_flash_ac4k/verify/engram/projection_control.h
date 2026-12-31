// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dev_mem_map.h"
#include "hostdev/dev_msgs.h"
#include "internal/tt-1xx/cache.h"

namespace engram_control {
// Blackhole TRISCs have no initialized sem_l1_base. Use the launch's
// semaphore offset exactly as in firmware. All three threads observe the
// same immutable nonzero value before choosing an operand geometry.
inline uint32_t wait_layout(uint32_t offset = 0) {
    const uint32_t idx = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
    const auto& cfg = (*GET_MAILBOX_ADDRESS_DEV(launch))[idx].kernel_config;
    constexpr uint32_t core = ProgrammableCoreType::TENSIX;
    const uint32_t addr = cfg.kernel_config_base[core] + cfg.sem_offset[core] + offset;
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    uint32_t token;
    do {
        invalidate_l1_cache();
        token = *flag;
    } while (token == 0);
    return token;
}
}  // namespace engram_control
