// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block_owner.h"
#include <stdint.h>

namespace indexer {
// Interleave the rows belonging to one destination rank in page order.
// A ticket fixes both the receiving core and the local 32 KiB inbox slot.
// Every source uses the *destination's* row lengths to compute it.
template <uint32_t owners>
struct BlockJobs {
    static_assert(owners >= 1 && owners <= 3);
    static constexpr uint32_t per_owner = 3;
    static constexpr uint32_t workers = per_owner * owners;
    static constexpr uint32_t slots = (64 + per_owner - 1) / per_owner;
    static_assert(slots <= 32);

    static constexpr uint32_t pending_mask(uint32_t n) { return n == 32 ? 0xffffffffu : (1u << n) - 1; }
    uint32_t blocks[owners];

    static constexpr uint32_t pages(uint32_t n) { return n <= 2048 ? 0 : (n + 2047) / 2048; }

    uint32_t ticket(uint32_t owner, uint32_t page) const {
        uint32_t position = 0;
#pragma GCC unroll 3
        for (uint32_t j = 0; j < owners; ++j) {
            const uint32_t end = page + (j < owner);
            const uint32_t count = pages(blocks[j]);
            position += count < end ? count : end;
        }
        return position;
    }

    template <typename Visible>
    static BlockJobs on_rank(uint32_t rank, Visible visible) {
        BlockJobs jobs{};
#pragma GCC unroll 3
        for (uint32_t j = 0; j < owners; ++j) jobs.blocks[j] = visible(block_row(8 * j + rank));
        return jobs;
    }

    struct Target {
        uint32_t rank, worker, offset, flag;
    };

    template <typename Visible>
    static Target target(uint32_t row, uint32_t off, uint32_t source, Visible visible) {
        const uint32_t rank = block_rank(row);
        const auto jobs = on_rank(rank, visible);
        return jobs.route(row, off, source);
    }

    Target route(uint32_t row, uint32_t off, uint32_t source) const {
        const uint32_t rank = block_rank(row);
        const uint32_t pos = ticket(row / 8, off / 2048);
        const uint32_t slot = pos / workers;
        return {rank, pos % workers, (slot * 8 + source) * 4096, slot * 16};
    }

    // The two routing planes carry even and odd rows. A plane therefore
    // serves four peers. Its local CB20 is normally only an address anchor
    // for the *remote* inbox. Cache a 16-bit (slot, worker) pair for each
    // possible page here while the scoring cores are still busy.
    static constexpr uint32_t page_capacity = 64;
    static constexpr uint32_t entries = owners * 4 * page_capacity;
    static_assert(entries * sizeof(uint16_t) <= 2048);

    template <typename Table, typename Visible>
    static void plan(Table table, uint32_t plane, Visible visible) {
        for (uint32_t peer = plane; peer < 8; peer += 2) {
            uint32_t count[owners];
#pragma GCC unroll 3
            for (uint32_t i = 0; i < owners; ++i) count[i] = pages(visible(block_row(8 * i + peer)));
            uint32_t worker = 0, slot = 0;
            for (uint32_t page = 0; page < page_capacity; ++page) {
                bool more = false;
#pragma GCC unroll 3
                for (uint32_t i = 0; i < owners; ++i) {
                    if (page >= count[i])
                        continue;
                    more = true;
                    // Pinned-only tails occupy a ticket even when no fabric
                    // payload is needed for that particular page.
                    const uint32_t row = block_row(8 * i + peer);
                    table[(row / 2) * page_capacity + page] = (slot << 4) | worker;
                    if (++worker == workers) {
                        worker = 0;
                        ++slot;
                    }
                }
                if (!more)
                    break;
            }
        }
    }

    template <typename Table>
    static Target lookup(Table table, uint32_t row, uint32_t off, uint32_t source) {
        const uint32_t packed = table[(row / 2) * page_capacity + off / 2048];
        const uint32_t flag = packed & ~15u;
        return {block_rank(row), packed & 15u, (flag << 11) + source * 4096, flag};
    }

    // Uniform work control, up to 32 words plus a count at 1M.
    // Bits 0..5 keep the original page, 6..7 the row owner and 8..19
    // the visible page length including the forced newest entry.
    template <typename Words>
    uint32_t assign(uint32_t worker, Words words) const {
        uint32_t index = 0, next = worker, used = 0;
        for (uint32_t page = 0;; ++page) {
            const uint32_t begin = index;
#pragma GCC unroll 3
            for (uint32_t j = 0; j < owners; ++j) {
                if (page < pages(blocks[j]) && index++ == next) {
                    const uint32_t remain = blocks[j] - page * 2048;
                    const uint32_t size = remain > 2048 ? 2048 : remain;
                    words[used++] = (size << 8) | (j << 6) | page;
                    next += workers;
                }
            }
            if (index == begin)
                return used;
        }
    }
};
}  // namespace indexer
