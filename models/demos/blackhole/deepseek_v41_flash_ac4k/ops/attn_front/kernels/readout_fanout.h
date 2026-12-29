// SPDX-License-Identifier: Apache-2.0
#pragma once

// The host checks that all three physical rectangles are contiguous.
// Keep the source addresses valid until the final acknowledgement.
template <typename Issue>
inline void visit_readout(uint32_t i, uint32_t x0, uint32_t y0, uint32_t x7, Issue issue) {
    const uint32_t x = i < 16 ? x0 + i % 4 : (i < 28 ? x7 + i % 4 : x7 - 1);
    const uint32_t y = y0 + (i < 16 ? i / 4 : (i < 28 ? (i - 16) / 4 : 6 + i - 28));
    issue(x, y);
}

template <uint32_t count, uint32_t stride, typename Payload, typename Signal, typename Drain>
inline void unicast_readers(
    uint32_t first, uint32_t x0, uint32_t y0, uint32_t x7, Payload payload, Signal signal, Drain drain) {
    auto visit = [&](auto issue) {
        for (uint32_t j = 0; j < count; ++j) {
            visit_readout(first + j * stride, x0, y0, x7, issue);
        }
    };
    visit(payload);
    // The two writes may use separate command buffers. Require completed
    // data writes at all destinations before issuing any ready word.
    drain();
    visit(signal);
    drain();
}

// The gate core handles the first group of the second rectangle. The
// other groups assemble a copy of the same FP32 matrix on a local reader.
constexpr uint32_t rms_relay_first = 16;
template <uint32_t group>
constexpr bool rms_width = group == 2 || group == 4 || group == 8 || group == 16;

template <uint32_t group>
constexpr bool rms_receiver(uint32_t k) {
    static_assert(rms_width<group>);
    return k != rms_relay_first && k % group == 0;
}

template <uint32_t group, typename Payload, typename Signal, typename Drain>
inline void send_rms_partial(
    uint32_t k,
    uint32_t x0,
    uint32_t y0,
    uint32_t x7,
    uint32_t relay_x,
    uint32_t relay_y,
    Payload payload,
    Signal signal,
    Drain drain) {
    static_assert(rms_width<group>);
    auto visit = [&](auto issue) {
        constexpr uint32_t receivers = 32 / group;
        for (uint32_t j = 0; j < receivers; ++j) {
            // Rotate the first destination. A receiver already owns its
            // own row and must never transfer it back onto itself.
            const uint32_t first = ((j + k) % receivers) * group;
            if (first == rms_relay_first) {
                issue(relay_x, relay_y);
            } else if (first != k) {
                visit_readout(first, x0, y0, x7, issue);
            }
        }
    };
    visit(payload);
    drain();
    visit(signal);
}

// Readers with local shards are numbered in C0 + C1 order. One reader
// per group receives from the gate core, then sends to its own peers.
template <uint32_t group = 1, typename Payload, typename Signal, typename Drain>
inline void unicast_readout(uint32_t x0, uint32_t y0, uint32_t x7, Payload payload, Signal signal, Drain drain) {
    static_assert(group == 1 || group == 4 || group == 8);
    unicast_readers<32 / group, group>(0, x0, y0, x7, payload, signal, drain);
}

template <uint32_t group, typename Payload, typename Signal, typename Drain>
inline void forward_readout(
    uint32_t k, uint32_t x0, uint32_t y0, uint32_t x7, Payload payload, Signal signal, Drain drain) {
    static_assert(rms_width<group>);
    if (k % group == 0) {
        unicast_readers<group - 1, 1>(k + 1, x0, y0, x7, payload, signal, drain);
    }
}
