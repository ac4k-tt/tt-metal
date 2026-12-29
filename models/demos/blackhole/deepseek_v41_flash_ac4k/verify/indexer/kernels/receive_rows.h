// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "qk_queue.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

// Producer credit always uses semaphore 2 on the QK worker. On the
// receiver, leave semaphore 2 to QR multicast when reusing a projector.
template <uint32_t sources, uint32_t gate, uint32_t signal, class Address>
inline void receive_rows(Address address) {
    using Ptr = volatile tt_l1_ptr uint32_t*;
    auto* meta = reinterpret_cast<Ptr>(get_write_ptr(5));
    noc_semaphore_wait(reinterpret_cast<Ptr>(get_semaphore(signal + 4)), sources);
    uint32_t rounds = 0, rows = 0, total = 0;
    uint64_t credit[sources];
    Ptr ready[sources];
    for (uint32_t p = 0; p < sources; ++p) {
        const uint32_t count = meta[16 + 8 * p];
        if (count > rounds) {
            rounds = count;
            rows = meta[17 + 8 * p];
        }
        total += count;
        const uint32_t xy = address(p);
        credit[p] = safe_get_noc_addr(xy >> 8, xy & 255, get_semaphore(2));
        ready[p] = reinterpret_cast<Ptr>(get_semaphore(signal + p));
    }
    meta[0] = rounds;
    meta[1] = rows;
    cb_push_back(5, 1);
    cb_push_back(gate, sources * 6);
    // Reserve one fixed CB page per source and round. Inactive slots and
    // short final stripes consume the same number of credits, no data.
    for (uint32_t i = 0; i < rounds; ++i) {
        for (uint32_t p = 0; p < sources; ++p) {
            cb_reserve_back(14, 24);
            if (i < meta[16 + 8 * p]) {
                if (i >= indexer::qk_depth)
                    noc_semaphore_inc(credit[p], 1);
                noc_semaphore_wait_min(ready[p], i + 1);
            }
            cb_push_back(14, 24);
        }
    }
    noc_async_atomic_barrier();
}
