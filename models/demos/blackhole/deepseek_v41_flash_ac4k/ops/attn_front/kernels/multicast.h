// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// Install a non-posted multicast command and its rectangle without
// issuing a request. No other write may use this buffer until the final
// packet for the rectangle has been issued.
inline void h_multicast_route(uint64_t rectangle) {
    tt_buf_rw::note_opaque();
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
    }
    noc_write_init_state<write_cmd_buf, CQ_NOC_Mkp>(noc_index, NOC_MULTICAST_WRITE_VC);
    noc_write_with_state<noc_mode, write_cmd_buf, CQ_NOC_sNdl, CQ_NOC_send, CQ_NOC_wait, false>(
        noc_index, 0, rectangle, 0, 0);
}

// Keep the destination coordinates. Write the two local addresses and
// length, accounting for a single request and all acknowledgements.
inline void h_multicast_packet(uint32_t src, uint64_t dst, uint32_t size, uint32_t recipients) {
    RECORD_NOC_EVENT_WITH_ADDR(NocEventType::WRITE_MULTICAST, src, dst, size, NOC_MULTICAST_WRITE_VC, false, noc_index);
    DEBUG_SANITIZE_NOC_MULTI_WRITE_TRANSACTION(noc_index, dst, src, size);
    noc_write_with_state<noc_mode, write_cmd_buf, CQ_NOC_SnDL>(noc_index, src, dst, size, recipients);
}
