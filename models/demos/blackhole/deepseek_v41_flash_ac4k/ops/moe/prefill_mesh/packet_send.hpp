// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

// The producer reserves packets in a circular buffer whose depth is an
// integral multiple of send_batch. Both header and data must stay live
// until the issuing NoC has fetched the final word of that packet.
#ifdef PIPE_SEND
constexpr uint32_t send_batch = 4;
#else
constexpr uint32_t send_batch = 1;
#endif

template <uint32_t cb, uint32_t pages, uint32_t bytes>
struct PacketSender {
    uint32_t pending = 0;

    template <class Sender>
    inline void send(Sender& sender, uint32_t header) {
        cb_wait_front(cb, (pending + 1) * pages);
        const uint32_t buf = get_read_ptr(cb) + bytes * pending;
        sender.wait_for_empty_write_slot();
        sender.send_current_slot_non_blocking(buf, bytes, header);
        if (++pending == send_batch) {
            flush();
        }
    }

    inline void flush() {
        if (pending) {
            noc_async_writes_flushed();
            cb_pop_front(cb, pending * pages);
            pending = 0;
        }
    }
};
