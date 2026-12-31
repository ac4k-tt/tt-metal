// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

inline uint32_t notify(uint32_t i, uint32_t value = 1) {
    const uint32_t signal = get_semaphore(i);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal), value);
    return signal;
}

inline uint64_t destination(uint32_t peer, uint32_t offset) {
    const uint32_t xy = get_arg_val<uint32_t>(2 + peer);
    return get_noc_addr(xy & 65535, xy >> 16, offset);
}
inline void ready_for_consumers(uint32_t id) {
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t flag = get_semaphore(1 + id);
    noc_async_write_barrier();
    for (uint32_t i = 0; i < count; ++i) {
        noc_semaphore_inc(destination((i + 5 * id) % count, flag), 1);
    }
    noc_async_atomic_barrier();
}
