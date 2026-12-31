// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(UNPACK_GATE) && defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE) && !defined(LLK_SAN_ENABLE)
#define INDEXER_UNPACK_GATE

// HEAD_PAIRS also controls the projection preceding a shared gate.
// Every remote producer assembles all 32 heads in CB4 before sending.
// Only a local dot product can leave the two halves in separate tiles.

namespace indexer {

// The regular full-tile AB matmul occupies UNPACK replay slots 0..11.
// Both BF16 sources are contiguous. Ch0 W advances by one input tile,
// without advancing the destination row in either bank.
constexpr uint32_t gate_instructions = 13;
inline void record_gate_unpack() {
    load_replay_buf(12, gate_instructions, [] {
        // Match LLK partial-face UNPACK. The two 8x16 faces go into
        // rows 0..7 and 16..23. Reset both Z counters but preserve W.
        TTI_UNPACR_NOP(SrcB, 0, 0, 0, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SrcB, 0x11, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(SrcB, 0x11, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);
        TTI_INCADCZW(p_setadc::UNP_B, 0, 0, 1, 0);
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_INCADCZW(p_setadc::UNP_A, 0, 0, 1, 0);
        }
    });
}

// The reader reserves 24 score tiles per group, including for K3.
// No row crosses a CB wrap. Keep the standard LLK context handoff,
// amortizing it over all active rows of this one group.
inline void unpack_gate(
    uint32_t gate,
    uint32_t scores,
    uint32_t rows,
    uint32_t first_gate = 0,
    bool partial = false,
    uint32_t columns = 4) {
    state_configure(scores, gate, __builtin_LINE());
    const uint32_t a = get_local_cb_interface(get_operand_id(scores)).fifo_rd_ptr - 1;
    const auto& weights = get_local_cb_interface(get_operand_id(gate));
    const uint32_t b = weights.fifo_rd_ptr - 1 + first_gate * weights.fifo_page_size;
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(a, b, get_cfg_pointer());
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    // A partial first group may still lack the last row or pair.
    // The second wait includes the inactive padding.
    constexpr uint32_t remaining = 1;
    for (uint32_t row = 0; row < rows; ++row) {
        if (partial && row + remaining == rows)
            cb_wait_front(scores, 24);
        lltt::replay(12, gate_instructions);
    }
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
}  // namespace indexer
#endif
