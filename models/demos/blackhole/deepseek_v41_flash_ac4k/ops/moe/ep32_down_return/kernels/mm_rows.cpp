// SPDX-License-Identifier: Apache-2.0
#include "mm.hpp"

namespace {
using namespace flow;
// Slot codes in the schedule refer to full rows of the preceding bank.
// Copy each live suffix into a densely packed prefix of the next bank.
// The 60 matrix writers partition the row indices without duplication.
inline void carry_rows(uint32_t g, const volatile tt_l1_ptr uint32_t* lim, uint32_t worker) {
    const uint32_t n = lim[30];
    if (!n) {
        return;
    }
    constexpr uint32_t carry_batch = STORED_ROWS == 40 ? 2 : 4;
    const uint32_t buf = get_write_ptr(4), base = get_write_ptr(raw);
    uint32_t e = 0, before = 0;
    // Consecutive experts share one packed prefix. Copy complete FP32
    // rows via NoC, in groups sized to the staging buffer.
    for (uint32_t start = worker; start < n; start += carry_batch * mm) {
        for (uint32_t i = 0; i < carry_batch && start + i * mm < n; ++i) {
            const uint32_t row = start + i * mm;
            while (before + (lim[17 + e] >> 27) <= row) {
                before += lim[17 + e] >> 27;
                ++e;
            }
            const uint32_t old = ((lim[17 + e] >> tile_bits) & local_row_mask) + row - before;
            noc_async_read(raw_row(g - 1, old, base), buf + i * vec, vec);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < carry_batch && start + i * mm < n; ++i) {
            uint32_t row = start + i * mm;
            noc_async_write(buf + i * vec, raw_row(g, row, base), vec);
        }
        noc_async_write_barrier();
    }
    noc_semaphore_inc(addr(0, arrival(g, 0)), 1);
}
}  // namespace

void kernel_main() {
    using namespace flow;
    const auto x = TensorAccessor(xa, tensor(0), 1088u);
    const uint32_t lane = get_arg_val<uint32_t>(0), col = get_arg_val<uint32_t>(1);
    Broadcast<false> bus;
    const auto plan = TensorAccessor(ep, tensor(2), 128u);
    uint32_t epochs = 1;
    uint32_t meta = 0;
    if constexpr (!DENSE_EXPERTS) {
        cb_wait_front(ex, MAX_EPOCHS);
        meta = get_read_ptr(ex);
        epochs = *ptr(meta);
    }
    wait(get_semaphore(start));
    auto prefetch = [&](uint32_t tile) {
        cb_reserve_back(input, tiles);
        if (bus.sender) {
            const uint32_t base = get_write_ptr(input);
            for (uint32_t j = 0; j < tiles; j++) {
                noc_async_read<1088>(x.get_noc_addr(tile * tiles + j), base + j * 1088, 1088);
            }
            noc_async_read_barrier();
            bus.send(base, tiles * 1088);
        } else {
            bus.get();
        }
        cb_push_back(input, tiles);
    };
    for (uint32_t g = 0; g < epochs; g++) {
        if constexpr (DENSE_EXPERTS) {
            // Keep the schedule separate from the two multicast tickets.
            meta = get_write_ptr(scratch) + 64;
            noc_async_read_page(g, plan, meta);
            noc_async_read_barrier();
            epochs = *ptr(meta);
        }
        auto* lim = ptr(meta + (DENSE_EXPERTS ? 0 : 128 * g));
        uint32_t n = lim[3];
        uint32_t next = 0, pos = 0;
        auto load_row = [&](uint32_t j) {
            while (lim[4 + next] <= j) {
                pos = lim[4 + next];
                ++next;
            }
            prefetch((lim[17 + next] & ((1u << tile_bits) - 1)) + (j - pos));
        };
        if (lane < n) {
            load_row(lane);
        }
        const uint32_t prefix = DENSE_EXPERTS ? lim[31] : 0;
        if constexpr (DENSE_EXPERTS) {
            if (g) {
                wait(get_semaphore(reusable), g);
                carry_rows(g, lim, col * lanes + lane);
            }
        } else if (g >= 2) {
            wait(get_semaphore(reusable), g - 1);
        }
        for (uint32_t r = lane; r < n; r += lanes) {
            if (r + lanes < n) {
                load_row(r + lanes);
            }
            if constexpr (rolling) {
                // Stop each lane once at its first reused block. Carried
                // suffixes occupy at most 13 blocks of the private prefix.
                const uint32_t slot = prefix + r;
                if (g && slot >= independent && slot < independent + lanes) {
                    wait(get_semaphore(shared_ready), g);
                }
            }
            cb_wait_front(activation, 8);
            const uint32_t base = get_read_ptr(activation);
            const uint32_t row_base = get_write_ptr(raw) + col * 1024;
            // Each of the 20 column groups writes 256 FP32 values per
            // token. The coordinator publishes the block after all 20 finish.
            for (uint32_t j = 0; j < 32; j++) {
                noc_async_write<1024>(base + j * 1024, raw_row(g, 32 * (prefix + r) + j, row_base), 1024);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(addr(0, arrival(g, (prefix + r) / quantum)), 1);
            cb_pop_front(activation, 8);
        }
    }
    noc_async_full_barrier();
}
