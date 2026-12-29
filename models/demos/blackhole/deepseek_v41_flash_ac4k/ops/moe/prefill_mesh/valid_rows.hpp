// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

#ifdef PREFILL_LENGTH_WORD
// The first page of the replicated P control table is in bank zero.
// Its CQ0 update precedes the chunk trace. This read uses existing scratch.
inline uint32_t prefill_rows(uint32_t addr, uint32_t scratch) {
    noc_async_read(get_noc_addr_from_bank_id<true>(0, addr), scratch, 64);
    noc_async_read_barrier();
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch)[PREFILL_LENGTH_WORD];
}
#endif
