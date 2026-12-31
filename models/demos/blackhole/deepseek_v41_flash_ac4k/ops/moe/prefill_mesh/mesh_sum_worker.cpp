// SPDX-License-Identifier: Apache-2.0
#include "mesh_sum.hpp"
using namespace sum32;
void kernel_main() {
    const auto dst = TensorAccessor(TensorAccessorArgs<2>(), get_arg_val<uint32_t>(0), 2048u);
    const uint32_t w = get_arg_val<uint32_t>(1);
    for (uint32_t i = 0; i < receive_packets; ++i) {
        *words(arrived(i)) = 0;
    }
    for (uint32_t i = 0; i < 32; ++i) {
        *words(consumed(i)) = 0;
    }
    const uint32_t pages = get_read_ptr(output);
#ifdef DP_INBOX
    const bool local = (get_arg_val<uint32_t>(2 + 31) & 15) >= ports;
#else
    constexpr bool local = true;
#endif
    cb_reserve_back(9, 32);
    noc_semaphore_inc(address(0, get_semaphore(0)), 1);
    wait(get_semaphore(1));
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = live_rows(0);
    auto active = [&](uint32_t step) { return (get_arg_val<uint32_t>(2 + step) >> 16) * rows < valid; };
#else
    auto active = [](uint32_t) { return true; };
#endif
    for (uint32_t half = 0; half < 2; ++half) {
        cb_reserve_back(remote, receive_packets * burst);
        uint32_t cursor = 0;
        auto retire = [&](uint32_t step) {
            if (active(step) && (!local || step < 31)) {
                wait(consumed(step), half + 1);
            }
            cb_pop_front(output, slots * burst);
        };
        for (uint32_t step = 0; step < 32; ++step) {
            const uint32_t code = get_arg_val<uint32_t>(2 + step);
            const uint32_t port = code & 15, children = (code >> 4) & 255;
            const bool live = active(step);
            if (step >= window) {
                retire(step - window);
            }
            for (uint32_t j = 0; j < slots; ++j) {
                for (uint32_t c = 0; c < children; ++c) {
                    if (!j && live) {
                        wait(arrived(cursor), half + 1);
                        if (w < ports) {
                            for (uint32_t t = w + ports; t < workers; t += ports) {
                                noc_semaphore_inc(worker(t, arrived(cursor)), 1);
                            }
                        }
                    }
                    ++cursor;
                    cb_push_back(remote, burst);
                }
                const uint32_t before = step < window ? step : window - 1;
                cb_wait_front(output, (before * slots + j + 1) * burst);
                if (local && step == 31) {
                    const uint32_t p = pages + ((step % window) * slots + j) * packet;
                    const uint32_t owner = w % columns;
                    const uint32_t offset = ((w / columns * 2 + half) * slots + j) * packet;
                    if (!live) {
                        for (uint32_t k = 0; k < packet / 4; ++k) {
                            words(p)[k] = 0;
                        }
                    }
                    noc_async_write(p, worker(owner, get_write_ptr(9) + offset), packet);
                }
            }
            if (live && (!local || step < 31)) {
                noc_semaphore_inc(address(port, ready(w, step)), 1);
            }
        }
        if (cursor < receive_packets) {
            cb_push_back(remote, (receive_packets - cursor) * burst);
        }
        noc_async_write_barrier();
        for (uint32_t step = 32 - window; step < 32; ++step) {
            retire(step);
        }
        if (!half) {
            // All output slots have been consumed by the local port.
            // Wait for the compute thread to retire the last input packet.
            cb_reserve_back(remote, receive_packets * burst);
            noc_semaphore_inc(address(0, get_semaphore(4)), 1);
        }
    }
    if (local) {
        noc_semaphore_inc(worker(w % columns, get_semaphore(3)), 1);
    }
    if (w < columns) {
        wait(get_semaphore(3), (workers / columns) * (local ? 1 : 2));
        cb_push_back(9, 32);
        cb_wait_front(10, 32);
        for (uint32_t t = 0; t < 32; ++t) {
            noc_async_write(get_read_ptr(10) + 2048 * t, dst.get_noc_addr(w * 32 + t), 2048);
        }
        noc_async_writes_flushed();
        cb_pop_front(10, 32);
    }
    noc_async_full_barrier();
}
