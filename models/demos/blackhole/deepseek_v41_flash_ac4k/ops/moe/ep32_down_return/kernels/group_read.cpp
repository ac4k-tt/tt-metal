// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

void kernel_main() {
    using namespace flow;
    const auto plan = TensorAccessor(ep, tensor(2), 128u);
    const auto back = TensorAccessor(rec, tensor(3), 2048u);
    const uint32_t w = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(1);
    const uint32_t side = get_arg_val<uint32_t>(2) % 2;
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t p = get_write_ptr(scratch);
    // Four remote origins at most per worker plus this chip's own tokens.
    constexpr uint32_t queues = 5;
    constexpr uint32_t list_slots = bins * queues;
    constexpr uint32_t list_bytes = bins > 64 ? 3840 : 2560;
    static_assert(2 * list_slots * sizeof(uint32_t) <= list_bytes);
    const uint32_t buf = p + 128 + list_bytes;
    const uint32_t raw_base = get_write_ptr(raw);
    const uint32_t self = 1u << position(rank);
    auto publish = [&](uint32_t command) {
        cb_reserve_back(orders, 1);
        *ptr(get_write_ptr(orders)) = command;
        cb_push_back(orders, 1);
    };
    uint32_t epochs = 1, seq = 0;
    uint32_t phase[4] = {};
    for (uint32_t j = 0; j < n; j++) {
        phase[j] = 100 * ((get_arg_val<uint32_t>(5 + j) + rank) & 1);
    }

    for (uint32_t g = 0; g < epochs; g++) {
        noc_async_read_page(g, plan, p);
        noc_async_read_barrier();
        auto* desc = ptr(p);
        epochs = desc[0];
        const uint32_t lo = desc[1], hi = lo + desc[2];
        uint32_t records = 0;
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t peer = get_arg_val<uint32_t>(5 + j) & 255;
            for (uint32_t r = lo; r < hi;) {
                uint32_t len = 32 - (r % 32);
                if (len > hi - r) {
                    len = hi - r;
                }
                const uint32_t key = peer * rows + r;
                noc_async_read(back.get_noc_addr(key / 32, (key % 32) * 64), buf + records * 64, len * 64);
                records += len;
                r += len;
            }
        }
        // Local choices use the very same FP32 grouping logic as remote choices.
        for (uint32_t r = lo + w; r < hi; r += owners) {
            uint32_t key = rank * rows + r;
            noc_async_read<64>(back.get_noc_addr(key / 32, (key % 32) * 64), buf + records * 64, 64);
            ++records;
        }
        noc_async_read_barrier();

        auto ready = [&]() { wait(get_semaphore(group_ready), ++seq); };

        auto* front = ptr(p + 128);
        auto* tail = front + list_slots;
        for (uint32_t i = 0; i < 2 * list_slots; i++) {
            front[i] = 0;
        }
        uint32_t pos = n * (hi - lo);
        auto process = [&](const auto* item, uint32_t code) {
            const uint32_t k = item[0];
            cb_reserve_back(scales, 1);
            cb_reserve_back(src, 30);
            auto* coeff = ptr(get_write_ptr(scales));
            const uint32_t base = get_write_ptr(src);
            coeff[0] = k;
            for (uint32_t i = 0; i < k; i++) {
                uint32_t index = item[i + 1] & local_row_mask;
                coeff[i + 1] = item[i + 7];
                noc_async_read(raw_row(g, index, raw_base), base + i * vec, vec);
            }
            noc_async_read_barrier();
            cb_push_back(scales, 1);
            cb_push_back(src, 30);
            publish(code);
        };
        auto enqueue = [&](uint32_t dest_rank, uint32_t row, uint32_t j) {
            const uint32_t index = (j < n) ? j * (hi - lo) + row - lo : pos++;
            auto* item = ptr(buf + 64 * index);
            const uint32_t k = item[0];
            if (!k) {
                return;
            }
            // Both planes enumerate identical active groups. Only one computes each result.
            if (j < n) {
                phase[j] += dest_rank >> 24;
                uint32_t rail = phase[j] >= 200;
                phase[j] -= rail * 200;
                if (rail != side) {
                    return;
                }
            }
            uint32_t slot = pop(item[14] & (self - 1));
            uint32_t code = (dest_rank & 255) == rank ? local_mask : (remote_mask | (((dest_rank >> 8) & 255) << 16));
            code |= row * 6 + slot;
            // For a multi-hit token wait for every involved 32-row block,
            // even when activation order and Top-6 order are different.
            uint32_t last = 0;
            for (uint32_t j = 0; j < k; j++) {
                uint32_t t = item[1 + j] & local_row_mask;
                if (t > last) {
                    last = t;
                }
            }
            uint32_t q = last / (quantum * 32) * queues + j;
            item[15] = code;
            item[13] = 0;
            uint32_t addr = buf + 64 * index;
            if (tail[q]) {
                ptr(tail[q])[13] = addr;
            } else {
                front[q] = addr;
            }
            tail[q] = addr;
        };
        for (uint32_t j = 0; j < n; j++) {
            for (uint32_t r = lo; r < hi; r++) {
                enqueue(get_arg_val<uint32_t>(5 + j), r, j);
            }
        }
        for (uint32_t r = lo + w; r < hi; r += owners) {
            enqueue(rank, r, n);
        }

        const uint32_t ntiles = desc[3] + (DENSE_EXPERTS ? desc[31] : 0);
        uint32_t chunks = ntiles ? (ntiles + quantum - 1) / quantum : 1;
        if constexpr (balance_return_queues) {
            // Visit one row per destination from all published blocks.
            // Publication is cumulative. Readers may not pass the last
            // block needed by any of this token's local experts.
            uint32_t cursor[queues] = {}, current[queues] = {};
            const uint32_t completed_blocks = get_semaphore(group_ready);
            while (true) {
                const uint32_t available = *ptr(completed_blocks) - seq;
                const uint32_t limit = available < chunks ? available : chunks;
                // During startup the other chip may still be in Gate/Up.
                // Always drain every queue once all blocks are available.
                const uint32_t peers = g == 0 && limit < chunks ? *ptr(permissions()) : 0xffffffffu;
                bool progress = false;
                for (uint32_t j = 0; j <= n; ++j) {
                    if (j < n && !(peers & (1u << (get_arg_val<uint32_t>(5 + j) & 255)))) {
                        continue;
                    }
                    while (!current[j] && cursor[j] < limit) {
                        current[j] = front[cursor[j]++ * queues + j];
                    }
                    if (current[j]) {
                        auto* item = ptr(current[j]);
                        process(item, item[15]);
                        current[j] = item[13];
                        progress = true;
                    }
                }
                if (!progress) {
                    if (limit == chunks) {
                        break;
                    }
                    wait(completed_blocks, seq + limit + 1);
                }
            }
            seq += chunks;
        } else {
            for (uint32_t q = 0; q < chunks; q++) {
                ready();
                // Rotate among nonempty destination queues. Empty origin
                // rows do not consume a turn.
                auto* next = front + q * queues;
                uint32_t pending = n + 1;
                while (pending) {
                    pending = 0;
                    for (uint32_t j = 0; j <= n; j++) {
                        const auto a = next[j];
                        if (!a) {
                            continue;
                        }
                        process(ptr(a), ptr(a)[15]);
                        next[j] = ptr(a)[13];
                        if (next[j]) {
                            ++pending;
                        }
                    }
                }
            }
        }
        signal(0, retired + g % 2);
    }
    cb_reserve_back(scales, 1);
    *ptr(get_write_ptr(scales)) = 0;
    cb_push_back(scales, 1);
    publish(terminal);
    noc_async_atomic_barrier();
}
