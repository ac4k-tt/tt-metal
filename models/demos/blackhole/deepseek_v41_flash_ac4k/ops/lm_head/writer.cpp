// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
#ifdef LM_DRAFT_ROWS
    static_assert(LM_DRAFT_ROWS >= 1 && LM_DRAFT_ROWS <= 32);
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 16160 * sizeof(float));
#else
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 4096);
#endif
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint8_t net = 1 - ((worker / 8) & 1);
    cb_wait_front(LM_GATE, 1);
    const bool active = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(LM_GATE)) != 0;
    if (active) {
        constexpr uint32_t group_tiles = 160 / LM_H_GROUPS;
        for (uint32_t group = 0; group < LM_H_GROUPS; ++group) {
            cb_reserve_back(LM_H, group_tiles);
            noc_semaphore_wait(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 + group)), 32 / LM_H_GROUPS);
            cb_push_back(LM_H, group_tiles);
        }
    } else {
        auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(LM_LOGITS));
        for (uint32_t i = 0; i < 1024; ++i) tile[i] = 0;
    }
    for (uint32_t j = 0; j < 8; ++j) {
        if (active && j % 4 == 0)
            cb_wait_front(LM_LOGITS, j + 4);
        const uint32_t col = worker + 64 * j;
        if (col < 505) {
            const uint32_t src = get_read_ptr(LM_LOGITS) + (active ? 4096 * j : 0);
#ifdef LM_DRAFT_ROWS
            // Markov consumes one dense row per (step, user). Each tile row
            // is split over two faces, each containing 16 FP32 values.
            for (uint32_t r = 0; r < LM_DRAFT_ROWS; ++r) {
                const uint32_t row = src + (r / 16) * 2048 + (r % 16) * 64;
                const uint64_t dst = out.get_noc_addr(r, col * 128, net);
                noc_async_write_one_packet(row, dst, 64, net);
                noc_async_write_one_packet(row + 1024, dst + 64, 64, net);
            }
#else
            noc_async_write_one_packet(src, out.get_noc_addr(col, 0, net), 4096, net);
#endif
        }
    }
    noc_async_write_barrier(net);
}
