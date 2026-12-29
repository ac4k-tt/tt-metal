// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../qkv_tiles.h"

inline void qkv_reader() {
    auto* status = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9));
    noc_semaphore_wait_min(status, 1);
    const uint32_t live = *status - 1;
    cb_reserve_back(18, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18)) = live;
    cb_push_back(18, 1);
    if (live) {
        ac4k_verify::read_qkv_tiles<16, 160>(
            get_common_arg_val<uint32_t>(AF_Q_ARGS), get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
    }
}
