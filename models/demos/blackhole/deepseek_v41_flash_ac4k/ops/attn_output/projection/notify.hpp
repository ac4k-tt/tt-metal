// SPDX-License-Identifier: Apache-2.0
#pragma once

template <class Peer>
inline void signal_woa(Peer peer, uint32_t sem, uint32_t value, uint8_t route) {
    for (uint32_t i = 0; i < 16; ++i) {
        noc_semaphore_inc(peer(i, sem), value, route);
    }
}
