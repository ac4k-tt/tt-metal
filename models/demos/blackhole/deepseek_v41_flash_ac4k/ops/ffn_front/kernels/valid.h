// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "slots.h"
#include "api/dataflow/dataflow_api.h"

// Verify header, row 1. Upper descriptor bits describe the compact L0
// buffer and must never change the slot addresses of AttnOutput.
template <uint32_t WidthBytes, uint32_t Capacity, typename Accessor>
inline uint32_t read_valid_rows(const Accessor& ctrl, uint32_t scratch) {
    static_assert(WidthBytes >= 128 && (Capacity == 12 || Capacity == 24));
    noc_async_read(ctrl.get_noc_addr(1), scratch, 32);
    noc_async_read_barrier();
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    uint32_t rows = 0;
    for (uint32_t u = 0; u < Capacity / 6; ++u) {
        const uint32_t count = header[4 + u] & 255;
        if ((header[2] & (1u << u)) && (count == 4 || count == 6)) {
            rows |= ((1u << count) - 1) << (6 * u);
        }
    }
    return rows;
}

// Stream mode uses four rows with eight explicitly mapped columns.
// The two reference modes use four columns and skip worker row six.
template <bool Wide>
inline uint32_t readout_x(uint32_t x0, uint32_t rank) {
    if constexpr (Wide) {
        return (x0 >> ((rank % 8) * 4)) & 15;
    }
    return x0 + rank % 4;
}

template <bool Wide>
inline uint32_t readout_y(uint32_t y0, uint32_t rank) {
    if constexpr (Wide) {
        return y0 + rank / 8;
    }
    return y0 + rank / 4 + (rank >= 24);
}

// Release the same GDDR read phase on both data-movement processors.
// The 40 P workers form eight rows of five. Only the row leaders relay
// the deadline, so a single worker never has to issue 39 notifications.
// This timestamp paces injection. Data readiness always uses a barrier.
inline void announce_epoch(uint32_t rank, const uint32_t* xy, uint32_t slot, uint32_t delay) {
    if (rank % 5) {
        return;
    }
    const uint32_t address = get_semaphore(slot);
    auto* epoch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    auto send = [&](uint32_t peer) {
        const uint32_t corner = 4 * (peer / 20) + 2 * ((peer / 5) & 1);
        const uint32_t x = xy[corner] + peer % 5;
        const uint32_t y = xy[corner + 1] + ((peer / 10) & 1);
        noc_async_write_one_packet(address, get_noc_addr(x, y, address), 4);
    };
    if (rank == 0) {
        // Zero means no message yet. An odd deadline also avoids the
        // special value 2 that releases the writers for an empty group.
        noc_semaphore_set(epoch, (static_cast<uint32_t>(get_timestamp()) + delay) | 1u);
#pragma GCC unroll 7
        for (uint32_t row = 7; row > 0; --row) {
            send(row * 5);
        }
    } else {
        noc_semaphore_wait_min(epoch, 1);
    }
#pragma GCC unroll 4
    for (uint32_t i = 4; i > 0; --i) {
        send(rank + i);
    }
}

inline void wait_until_epoch(uint32_t deadline) {
    // Intervals here are a few microseconds. Signed subtraction also
    // covers wrap of the low 32 bits of the hardware cycle counter.
    while (static_cast<int32_t>(static_cast<uint32_t>(get_timestamp()) - deadline) < 0) {
    }
}
