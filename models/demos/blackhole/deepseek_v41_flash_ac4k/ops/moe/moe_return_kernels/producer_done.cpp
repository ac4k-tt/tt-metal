// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t peers = get_compile_time_arg_val(0);
    const uint32_t gate = get_arg_val<uint32_t>(0);
    for (uint32_t peer = 0; peer < peers; ++peer) {
        const auto target = get_noc_addr(get_arg_val<uint32_t>(1 + 2 * peer), get_arg_val<uint32_t>(2 + 2 * peer), gate);
        noc_semaphore_inc(target, 1);
    }
    noc_async_atomic_barrier();
}
