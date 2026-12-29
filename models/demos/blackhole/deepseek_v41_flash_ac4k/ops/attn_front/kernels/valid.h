// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "slots.h"
#include "api/dataflow/dataflow_api.h"

// Both senders get the same mask. Their common-argument offsets may
// differ. The host also assigns disabled workers their idle role.
inline uint32_t branch_mask() {
    // Static Programs only compile the sends for branches they own.
    return 3;
}

inline bool index_gate_enabled() { return (branch_mask() & 1) != 0; }

inline bool source_enabled() { return (branch_mask() & 2) != 0; }

// Verify header, row 1. Upper descriptor bits describe the compact L0
// buffer and must never change the slot addresses of AttnFront.
template <uint32_t WidthBytes, uint32_t Capacity, typename Accessor>
inline uint32_t read_valid_rows(const Accessor& ctrl, uint32_t scratch) {
    static_assert(WidthBytes >= 128 && (Capacity == 12 || Capacity == 24));
    noc_async_read(ctrl.get_noc_addr(1), scratch, 32);
    noc_async_read_barrier();
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    return physical_rows<Capacity>(header);
}
