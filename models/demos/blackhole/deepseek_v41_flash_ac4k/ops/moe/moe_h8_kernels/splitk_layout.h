// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>


namespace splitk {
constexpr uint32_t banks = 8;
constexpr uint32_t columns = 9;
// At most eight live rows. Banks 0..3 and 4..7 each occupy a pair of
// FP32 partial pages (Gate/Up); the four banks share disjoint face rows.
constexpr uint32_t panel_pages = 4;
// In the direct terminal block, finish K6-7 and K8 for the same output
// columns before moving on. Other split programs finish K6-7 for each
// column group before computing K8.
constexpr uint32_t down_tail_group(uint32_t i) {
    return i % 3;
}
constexpr bool down_tail_is_panel8(uint32_t i) {
    return i >= 3;
}
constexpr uint32_t k_tiles = 20;
constexpr uint32_t output_tiles = 20;
constexpr uint32_t bfp4_bytes = 576;
constexpr uint32_t bf16_bytes = 2048;
constexpr uint32_t fp32_bytes = 4096;

constexpr bool stream_reduce = true;

constexpr uint32_t cb_x = 0;
constexpr uint32_t cb_pair_weights = 1;
constexpr uint32_t cb_partial = 2;
constexpr uint32_t cb_down_weights = 3;
constexpr uint32_t cb_inbox = 4;
constexpr uint32_t cb_activation = 5;
constexpr uint32_t cb_output = 6;
constexpr uint32_t cb_terminal_fp32 = 14;
constexpr uint32_t cb_reduced = 10;
constexpr uint32_t activation_ready_sem = 14;
constexpr uint32_t owner_panel_step = columns;
inline uint32_t cb_slot_for_panel(uint32_t j, uint32_t sequence) {
    // B0 consumes both slots each block. Every other B advances by one and wraps every two blocks.
    return sequence % COLD_RING;
}
}  // namespace splitk
