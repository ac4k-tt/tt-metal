// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "splitk_layout.h"

namespace splitk {
constexpr uint32_t groups = get_compile_time_arg_val(0);
constexpr uint32_t down_sem = get_compile_time_arg_val(1);
constexpr uint32_t ready_sem[columns] = {
    get_compile_time_arg_val(2), get_compile_time_arg_val(3), get_compile_time_arg_val(4),
    get_compile_time_arg_val(5), get_compile_time_arg_val(6), get_compile_time_arg_val(7),
    get_compile_time_arg_val(8), get_compile_time_arg_val(9), get_compile_time_arg_val(10)};
constexpr uint32_t prefetch_remaining = get_compile_time_arg_val(11);
constexpr bool multicast = get_compile_time_arg_val(12) != 0;
static_assert(groups == 3 || groups == 9);

inline uint32_t bx(uint32_t bank) { return get_arg_val<uint32_t>(8 + 2 * bank); }
inline uint32_t by(uint32_t bank) { return get_arg_val<uint32_t>(9 + 2 * bank); }

inline void wait_and_clear(uint32_t semaphore, uint32_t count) {
    auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore));
    noc_semaphore_wait_min(ptr, count);
    noc_semaphore_set(ptr, 0);
}
}  // namespace splitk
