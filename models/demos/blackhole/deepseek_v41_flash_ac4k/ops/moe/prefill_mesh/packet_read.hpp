// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

// A reader can overlap NoC reads of independent payloads. Reserve all
// in-flight space, but publish only packets whose transaction has retired.
template <uint32_t cb, uint32_t pages, uint32_t bytes>
class PacketReader {
    static constexpr uint32_t depth = 8;
    static constexpr uint32_t ahead = 4;
    const uint32_t base = get_write_ptr(cb);
    uint32_t issued = 0;
    uint32_t published = 0;

    void release() {
        noc_async_read_barrier_with_trid(1 + published % depth);
        cb_push_back(cb, pages);
        ++published;
    }

public:
    void read(uint64_t source) {
        cb_reserve_back(cb, (issued - published + 1) * pages);
        const uint32_t slot = issued % depth;
        noc_async_read_set_trid(slot + 1);
        noc_async_read<bytes>(source, base + slot * bytes, bytes);
        if (++issued - published == ahead) {
            release();
        }
    }

    void drain() {
        // A later forwarding step can depend on the last payload of this one.
        while (issued != published) {
            release();
        }
        noc_async_read_set_trid(0);
    }
};
